"""Tests for Telegram bot allowlist, queue, duplicates, cancel, 4-message delivery, and callbacks."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.constants import ParseMode
from telegram.error import BadRequest, NetworkError, TimedOut
from telegram.ext import ApplicationHandlerStop

from bot.config import OneTapDefaults, ServerConfig, load_server_config
from bot.telegram_bot import (
    BotRuntime,
    JobStore,
    QueuedJob,
    build_application,
    build_result_keyboard,
    deliver_reel_messages,
)
from core.pipeline import JobResult
from core.youtube_clipper import WindowCandidate


def _make_config(tmp_path: Path, allowed_ids: list[int] | None = None) -> ServerConfig:
    return ServerConfig(
        telegram_token="123456789:AAH_test_bot_token_for_unit_tests_12345",
        allowed_user_ids=allowed_ids or [111222],
        ready_to_post_dir=str(tmp_path / "ready_to_post"),
        telegram_target_mb=45.0,
        notify_on_start=False,
        auto_update_ytdlp=False,
        one_tap=OneTapDefaults(),
    )


def test_allowlist_ignores_stranger_and_logs_only_id(tmp_path: Path, caplog) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    gate_handler = app.handlers[-1][0]
    stranger_update = SimpleNamespace(
        effective_user=SimpleNamespace(id=999888777, username="stranger"),
        effective_message=SimpleNamespace(text="https://youtu.be/dQw4w9WgXcQ"),
        effective_chat=SimpleNamespace(id=999888777),
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ApplicationHandlerStop):
            asyncio.run(gate_handler.callback(stranger_update, None))

    assert "999888777" in caplog.text
    assert "dQw4w9WgXcQ" not in caplog.text
    assert len(runtime.queued_items) == 0


def test_four_message_delivery_order_retry_seek_and_failures(tmp_path: Path) -> None:
    tg_mp4 = tmp_path / "reel_telegram.mp4"
    tg_mp4.write_bytes(b"\x00\x00\x00\x20ftypmp42")
    cov_jpg = tmp_path / "cover.jpg"
    cov_jpg.write_bytes(b"\xff\xd8\xff\xe0dummyjpg")

    events: list[tuple[str, dict]] = []
    mock_bot = MagicMock()
    video_attempts = 0

    async def fake_send_video(**kwargs):
        nonlocal video_attempts
        video_attempts += 1
        # Simulate reading the file handle to EOF on attempt 1 and timing out,
        # verifying attempt 2 receives a fresh non-empty file at byte 0!
        data = kwargs["video"].read()
        thumb_data = kwargs["thumbnail"].read()
        assert len(data) > 0
        assert len(thumb_data) > 0
        if video_attempts == 1:
            raise TimedOut("upload timed out once")
        events.append(("send_video", kwargs))
        return SimpleNamespace(message_id=101)

    async def fake_send_document(**kwargs):
        events.append(("send_document", kwargs))
        return SimpleNamespace(message_id=101)

    async def fake_send_message(**kwargs):
        events.append(("send_message", kwargs))
        return SimpleNamespace(message_id=102 + len(events))

    async def fake_delete_message(**kwargs):
        events.append(("delete_message", kwargs))
        return True

    mock_bot.send_video = fake_send_video
    mock_bot.send_document = fake_send_document
    mock_bot.send_message = fake_send_message
    mock_bot.delete_message = fake_delete_message

    import bot.telegram_bot as tb_mod

    orig_sleep = asyncio.sleep

    async def fast_sleep(_s):
        await orig_sleep(0)

    mp = pytest.MonkeyPatch()
    mp.setattr(tb_mod.asyncio, "sleep", fast_sleep)
    try:
        asyncio.run(
            deliver_reel_messages(
                bot=mock_bot,
                chat_id=111222,
                job_id="job123",
                telegram_reel_path=tg_mp4,
                cover_path=cov_jpg,
                short_caption="Quiet night < & >",
                hashtags_line="#meherr #darkcinema #reels",
                song="Nuvvunte Chaley - Anirudh",
                start_s=74.0,
                end_s=104.0,
                source="Heatmap + Audio",
                video_duration_s=240.0,
                clip_duration_s=30.0,
                subtitles_status="on",
                option_index=2,
                total_options=5,
                show_option_line=True,
                progress_message_id=55,
            )
        )
    finally:
        mp.undo()

    assert video_attempts == 2
    assert [e[0] for e in events] == [
        "send_video",
        "send_message",
        "send_message",
        "send_message",
        "delete_message",
    ]

    # MESSAGE 1: VIDEO only, NO caption, NO reply_markup
    m1 = events[0][1]
    assert m1.get("caption") is None
    assert m1.get("reply_markup") is None
    assert m1["supports_streaming"] is True
    assert m1["width"] == 1080
    assert m1["height"] == 1920

    # MESSAGE 2: CAPTION alone in <pre><code> block with escaped HTML chars, NO hashtags, NO keyboard
    m2 = events[1][1]
    assert m2["parse_mode"] == ParseMode.HTML
    assert m2["text"] == "<pre><code>Quiet night &lt; &amp; &gt;</code></pre>"
    assert m2.get("reply_markup") is None

    # MESSAGE 3: HASHTAGS alone in <pre><code> block, NO keyboard
    m3 = events[2][1]
    assert m3["parse_mode"] == ParseMode.HTML
    assert m3["text"] == "<pre><code>#meherr #darkcinema #reels</code></pre>"
    assert m3.get("reply_markup") is None

    # MESSAGE 4: TIME FRAME (plain text) + Subtitles line + Option line + inline keyboard ONLY here
    m4 = events[3][1]
    assert m4.get("parse_mode") is None
    assert "Song: Nuvvunte Chaley - Anirudh" in m4["text"]
    assert "Trimmed from: 01:14 - 01:44 (Heatmap + Audio)" in m4["text"]
    assert "Subtitles: on" in m4["text"]
    assert "Option 2 of 5" in m4["text"]
    assert "ready_to_post" not in m4["text"]
    kb = m4["reply_markup"]
    btn_texts = [b.text for row in kb.inline_keyboard for b in row]
    assert btn_texts == [
        "Try another part",
        "Solid backdrop",
        "More grain",
        "No hook",
        "20s",
        "45s",
        "Noir",
        "Warm Ember",
        "Cold Teal",
        "+BeatZoom",
        "+Viz",
        "+Float Subs",
    ]

    # Progress message deleted
    assert events[4][1]["message_id"] == 55

    # Verify BadRequest is NOT retried as NetworkError and video failure still sends Messages 2, 3, 4
    events.clear()
    bad_req_calls = 0

    async def fail_video_badreq(**_kwargs):
        nonlocal bad_req_calls
        bad_req_calls += 1
        raise BadRequest("File must be non-empty")

    async def fail_doc(**_kwargs):
        raise NetworkError("doc upload dropped")

    async def fail_del(**_kwargs):
        raise NetworkError("already deleted")

    mock_bot.send_video = fail_video_badreq
    mock_bot.send_document = fail_doc
    mock_bot.delete_message = fail_del

    mp.setattr(tb_mod.asyncio, "sleep", fast_sleep)
    try:
        asyncio.run(
            deliver_reel_messages(
                bot=mock_bot,
                chat_id=111222,
                job_id="job123",
                telegram_reel_path=tg_mp4,
                cover_path=cov_jpg,
                short_caption="Quiet night",
                hashtags_line="#meherr",
                song="Nuvvunte Chaley",
                start_s=10.0,
                end_s=40.0,
                source="Audio Energy Peak",
                video_duration_s=180.0,
                clip_duration_s=30.0,
                subtitles_status="requested, but this video has no captions (video has none)",
                progress_message_id=56,
            )
        )
    finally:
        mp.undo()

    assert bad_req_calls == 1  # BadRequest failed immediately without 4x retry!
    msg_calls = [e[1] for e in events if e[0] == "send_message"]
    assert len(msg_calls) == 4  # 1 error + Message 2 (caption) + Message 3 (hashtags) + Message 4 (time frame)
    assert "Could not upload video" in msg_calls[0]["text"]
    assert msg_calls[1]["text"] == "<pre><code>Quiet night</code></pre>"
    assert msg_calls[2]["text"] == "<pre><code>#meherr</code></pre>"
    assert "Subtitles: requested, but this video has no captions (video has none)" in msg_calls[3]["text"]


def test_duplicate_detection_queue_cancel_and_rerender_keeps_subs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    handlers_g0 = app.handlers[0]
    text_handler = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "MessageHandler")
    cb_handler = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CallbackQueryHandler")
    cancel_cmd = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CommandHandler" and "cancel" in h.commands)

    sent_replies: list[tuple[str, object]] = []

    async def _run_scenario() -> None:
        async def fake_reply(text, **kwargs):
            sent_replies.append((text, kwargs.get("reply_markup")))
            return SimpleNamespace(message_id=200 + len(sent_replies))

        # 1. Submit first URL with subs -> enqueues job
        upd1 = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(text="https://www.youtube.com/watch?v=SameVid1234 20s subs", reply_text=fake_reply),
        )
        await text_handler(upd1, None)
        assert len(runtime.queued_items) == 1
        assert runtime.queued_items[0].overrides["subs"] is True

        # 2. Duplicate within 1 hour -> asks "Render again"
        upd2 = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(text="https://youtu.be/SameVid1234", reply_text=fake_reply),
        )
        await text_handler(upd2, None)
        assert len(runtime.queued_items) == 1
        dup_text, dup_kb = sent_replies[-1]
        assert "already processed" in dup_text.lower()
        dup_cb_data = dup_kb.inline_keyboard[0][0].callback_data

        # 3. Click "Render again" -> forces enqueue
        monkeypatch.setattr("telegram.ext.ExtBot.send_message", AsyncMock(return_value=SimpleNamespace(message_id=301)))
        cb_dup = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=dup_cb_data,
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
            ),
        )
        await cb_handler(cb_dup, None)
        assert len(runtime.queued_items) == 2

        # 4. /cancel sets cancel_event
        active = runtime.queued_items[0]
        runtime.active_job = active
        upd_cancel = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(reply_text=fake_reply),
        )
        await cancel_cmd(upd_cancel, None)
        assert active.cancel_event.is_set() is True
        runtime.active_job = None

        # 5. Re-render ("Try another part", "Solid backdrop", "More grain") preserves original subs choice!
        cands = [
            WindowCandidate(10.0 * i, 10.0 * i + 30.0, 0.9 - i * 0.05, "Heatmap + Audio", rank=i).to_dict()
            for i in range(1, 6)
        ]
        j = store.get(active.job_id)
        assert j is not None
        j.status = "completed"
        j.candidates = cands
        j.option_index = 5
        j.subtitles_requested = True
        store.upsert(j)

        cb_next = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=f"next:{j.job_id}",
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
            ),
        )
        await cb_handler(cb_next, None)
        newest = runtime.queued_items[-1]
        assert newest.overrides["option"] == 1
        assert newest.overrides["subs"] is True
        assert newest.from_try_another is True

        # Solid backdrop keeps subs=True
        cb_solid = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=f"solid:{j.job_id}",
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
            ),
        )
        await cb_handler(cb_solid, None)
        assert runtime.queued_items[-1].overrides["backdrop"] == "solid"
        assert runtime.queued_items[-1].overrides["subs"] is True

        # More grain keeps subs=True
        cb_grain = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=f"grain:{j.job_id}",
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
            ),
        )
        await cb_handler(cb_grain, None)
        assert runtime.queued_items[-1].overrides["grain"] == 20
        assert runtime.queued_items[-1].overrides["subs"] is True

        # Crash recovery across restart
        j_int = store.get(newest.job_id)
        assert j_int is not None
        j_int.status = "running"
        store.upsert(j_int)

        reloaded = JobStore(path=tmp_path / "jobs.json")
        interrupted = reloaded.restore_interrupted()
        assert any(x.job_id == j_int.job_id and x.status == "failed" for x in interrupted)

    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 50.0)
    asyncio.run(_run_scenario())


def test_worker_queue_processes_fifo_sequentially(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    execution_log: list[str] = []
    active_count = 0
    max_concurrent = 0

    def fake_run_one_tap(url: str, overrides=None, progress_cb=None, cancel_event=None):
        nonlocal active_count, max_concurrent
        import time

        active_count += 1
        max_concurrent = max(max_concurrent, active_count)
        execution_log.append(f"start:{url}")
        if progress_cb:
            progress_cb("Reading video info", 0.1, "Reading video info")
            progress_cb("Rendering 50%", 0.6, "Rendering 50%")
        time.sleep(0.05)
        execution_log.append(f"end:{url}")
        active_count -= 1

        job_id = str((overrides or {}).get("job_id", "j"))
        tg_p = tmp_path / f"{job_id}_tg.mp4"
        tg_p.write_bytes(b"vid")
        cov_p = tmp_path / f"{job_id}_cov.jpg"
        cov_p.write_bytes(b"cov")
        return JobResult(
            job_id=job_id,
            folder_path=tmp_path / job_id,
            reel_path=tg_p,
            telegram_reel_path=tg_p,
            cover_path=cov_p,
            caption_path=tmp_path / "cap.txt",
            info_path=tmp_path / "info.json",
            title=f"Title for {url}",
            url=url,
            song="Song - Artist",
            hook_text="Hook",
            chosen_window=WindowCandidate(10.0, 40.0, 0.9, "Heatmap + Audio", rank=1),
            candidates=[WindowCandidate(10.0, 40.0, 0.9, "Heatmap + Audio", rank=1)],
            option_index=1,
            source_duration_s=180.0,
            clip_duration_s=30.0,
            encoder_used="libx264",
            short_caption="Short cap",
            poetic_caption="Poetic cap",
            cta_caption="CTA cap",
            hashtags=["#meherr"],
            hashtags_line="#meherr",
            subtitles_status="off",
            telegram_size_bytes=5 * 1024 * 1024,
        )

    delivered: list[str] = []
    progress_edits: list[str] = []

    async def fake_deliver(**kwargs):
        delivered.append(kwargs["job_id"])

    async def fake_edit_msg(*_a, **kwargs):
        if "text" in kwargs:
            progress_edits.append(str(kwargs["text"]))
        return True

    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 50.0)
    monkeypatch.setattr("bot.telegram_bot.run_one_tap", fake_run_one_tap)
    monkeypatch.setattr("bot.telegram_bot.deliver_reel_messages", fake_deliver)
    monkeypatch.setattr("telegram.ext.ExtBot.edit_message_text", fake_edit_msg)

    async def _run() -> None:
        worker = asyncio.create_task(runtime.worker_loop(app))
        await runtime.enqueue(QueuedJob("j1", 111222, 111222, "https://youtu.be/First111111", "First111111", {}, 1))
        await runtime.enqueue(QueuedJob("j2", 111222, 111222, "https://youtu.be/Second22222", "Second22222", {}, 2))
        await asyncio.wait_for(runtime.queue.join(), timeout=5.0)
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass

    asyncio.run(_run())
    assert max_concurrent == 1
    assert execution_log == [
        "start:https://youtu.be/First111111",
        "end:https://youtu.be/First111111",
        "start:https://youtu.be/Second22222",
        "end:https://youtu.be/Second22222",
    ]
    assert delivered == ["j1", "j2"]
    assert any("Uploading 5.0 MB to Telegram..." in msg for msg in progress_edits)


def test_nvenc_ping_targetmb_and_pickmode_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "server.json"
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store, config_path=cfg_path)
    app = build_application(runtime)

    handlers_g0 = app.handlers[0]
    cmd_map = {
        cmd: h.callback
        for h in handlers_g0
        if h.__class__.__name__ == "CommandHandler"
        for cmd in h.commands
    }

    monkeypatch.setattr(
        "bot.telegram_bot.diagnose_nvenc",
        lambda: (False, "Driver 529.04 is too old for FFmpeg NVENC 13.1", "NVIDIA GeForce RTX 2050, 529.04"),
    )
    monkeypatch.setattr("bot.telegram_bot.run_subtitle_selftest", lambda: (True, "OK (Noto Sans Telugu / Poppins)"))
    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 42.5)

    replies: list[str] = []

    async def fake_reply(text, **_kwargs):
        replies.append(text)
        return SimpleNamespace(message_id=900 + len(replies))

    upd = SimpleNamespace(
        effective_user=SimpleNamespace(id=111222),
        effective_chat=SimpleNamespace(id=111222),
        effective_message=SimpleNamespace(reply_text=fake_reply),
    )

    async def _run() -> None:
        await cmd_map["nvenc"](upd, SimpleNamespace(args=[]))
        assert "libx264" in replies[-1]
        assert "RTX 2050" in replies[-1]
        assert "Reason: Driver 529.04 is too old" in replies[-1]

        await cmd_map["ping"](upd, SimpleNamespace(args=[]))
        assert "libx264 [NVIDIA GeForce RTX 2050, 529.04]" in replies[-1]
        assert "Subtitles self-test: PASS" in replies[-1]
        assert "529.04" in replies[-1]
        assert "45 MB" in replies[-1]

        await cmd_map["targetmb"](upd, SimpleNamespace(args=["28"]))
        assert runtime.config.telegram_target_mb == 28.0
        assert "28.0 MB" in replies[-1]

        await cmd_map["pickmode"](upd, SimpleNamespace(args=[]))
        assert runtime.config.one_tap.pick_before_render is True
        assert "ON" in replies[-1]

    asyncio.run(_run())
    reloaded = load_server_config(cfg_path)
    assert reloaded.telegram_target_mb == 28.0
    assert reloaded.one_tap.pick_before_render is True


def test_candidate_picker_and_extra_message4_callbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    handlers_g0 = app.handlers[0]
    text_handler = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "MessageHandler")
    cb_handler = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CallbackQueryHandler")
    pick_cmd = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CommandHandler" and "pick" in h.commands)

    cands = [
        WindowCandidate(15.0 * i, 15.0 * i + 30.0, 0.9 - i * 0.05, "Heatmap + Audio", rank=i).to_dict()
        for i in range(1, 6)
    ]
    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 50.0)
    monkeypatch.setattr(
        "bot.telegram_bot.detect_top_candidates_for_picker",
        lambda _url, _dur, _max: ("Raw Title", "Cool Song - Artist", 240.0, cands),
    )
    monkeypatch.setattr("telegram.ext.ExtBot.send_message", AsyncMock(return_value=SimpleNamespace(message_id=401)))

    sent: list[tuple[str, object]] = []
    edited: list[tuple[str, object]] = []

    async def fake_reply(text, **kwargs):
        sent.append((text, kwargs.get("reply_markup")))

        async def fake_edit(new_text, **ek):
            edited.append((new_text, ek.get("reply_markup")))

        return SimpleNamespace(message_id=300 + len(sent), edit_text=fake_edit)

    async def _run() -> None:
        # 1. Text link with "pick" + "subs" opens picker instead of queuing immediately
        upd_pick = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(
                text="https://youtu.be/PickVid1111 subs 30s pick",
                reply_text=fake_reply,
            ),
        )
        await text_handler(upd_pick, None)
        assert len(runtime.queued_items) == 0
        assert len(runtime.pending_picks) == 1
        pick_text, pick_kb = edited[-1]
        assert "Cool Song - Artist" in pick_text
        opt2_data = pick_kb.inline_keyboard[0][1].callback_data
        assert opt2_data.endswith(":2")

        # Select Option 2 -> queues job with option=2, subs=True, and cached candidates
        cb_opt2 = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=opt2_data,
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
                edit_message_text=AsyncMock(),
            ),
        )
        await cb_handler(cb_opt2, None)
        assert len(runtime.queued_items) == 1
        q_item = runtime.queued_items[-1]
        assert q_item.overrides["option"] == 2
        assert q_item.overrides["subs"] is True
        assert len(q_item.overrides["candidates"]) == 5

        # 2. /pick command then Cancel leaves queue unchanged
        upd_cmd_pick = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(text="/pick https://youtu.be/PickVid2222", reply_text=fake_reply),
        )
        await pick_cmd(upd_cmd_pick, None)
        _, cancel_kb = edited[-1]
        cancel_data = cancel_kb.inline_keyboard[-1][-1].callback_data
        assert cancel_data.endswith(":cancel")

        cb_cancel = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            callback_query=SimpleNamespace(
                data=cancel_data,
                message=SimpleNamespace(chat_id=111222),
                answer=AsyncMock(),
                edit_message_text=AsyncMock(),
            ),
        )
        await cb_handler(cb_cancel, None)
        assert len(runtime.queued_items) == 1

        # 3. Extra Message 4 buttons: blur, nohook, hookon, dur:45 (drops candidates), look:noir (keeps subs)
        job_rec = store.get(q_item.job_id)
        assert job_rec is not None
        job_rec.status = "completed"
        job_rec.candidates = cands
        job_rec.option_index = 2
        job_rec.subtitles_requested = True
        store.upsert(job_rec)

        kb_toggled = build_result_keyboard(job_rec.job_id, backdrop="solid", nohook=True, duration=45, look="Noir")
        toggled_labels = [b.text for row in kb_toggled.inline_keyboard for b in row]
        assert "Blur backdrop" in toggled_labels
        assert "With hook" in toggled_labels
        assert "20s" in toggled_labels and "30s" in toggled_labels
        assert "Noir" not in toggled_labels and "Meherr Dark" in toggled_labels

        for action_cb in (
            f"blur:{job_rec.job_id}",
            f"nohook:{job_rec.job_id}",
            f"hookon:{job_rec.job_id}",
            f"look:{job_rec.job_id}:noir",
            f"dur:{job_rec.job_id}:45",
        ):
            await cb_handler(
                SimpleNamespace(
                    effective_user=SimpleNamespace(id=111222),
                    callback_query=SimpleNamespace(
                        data=action_cb,
                        message=SimpleNamespace(chat_id=111222),
                        answer=AsyncMock(),
                    ),
                ),
                None,
            )

        q_items = runtime.queued_items
        assert q_items[-5].overrides["backdrop"] == "blur"
        assert q_items[-5].overrides["subs"] is True
        assert q_items[-4].overrides["nohook"] is True
        assert q_items[-3].overrides["nohook"] is False
        assert q_items[-2].overrides["look"] == "Noir"
        assert q_items[-2].overrides["subs"] is True
        assert "candidates" in q_items[-2].overrides
        assert q_items[-1].overrides["duration"] == 45
        assert q_items[-1].overrides["option"] == 1
        assert "candidates" not in q_items[-1].overrides
        assert q_items[-1].overrides["subs"] is True

    asyncio.run(_run())


def test_history_and_cleanup_management_flows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    ready_dir = cfg.resolved_ready_to_post_dir()
    old_folder = ready_dir / "2026-11-01_1200_Old_Track"
    new_folder = ready_dir / "2026-11-29_1500_New_Track"
    for folder, title in ((old_folder, "Old Track"), (new_folder, "New Track")):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "reel_telegram.mp4").write_bytes(b"0" * 1024 * 1024)
        (folder / "reel.mp4").write_bytes(b"1" * 1024 * 1024)
        (folder / "cover.jpg").write_bytes(b"jpg")
        (folder / "caption.txt").write_text(
            "=== CAPTION VARIANT 2 (POETIC) ===\nNight drive.\n\n=== HASHTAGS (2) ===\n#meherr #dark\n",
            encoding="utf-8",
        )
        (folder / "info.json").write_text(
            json.dumps(
                {
                    "job_id": title.replace(" ", "_"),
                    "created_at": "2026-11-29T15:00:00",
                    "title": title,
                    "song": title,
                    "chosen_window": {"start_s": 10.0, "end_s": 40.0, "source": "Heatmap"},
                    "subtitles": {"status": "on"},
                    "preset": {"active_look": "Noir", "backdrop": "blur", "hook_enabled": True},
                    "durations": {"source_s": 200.0, "clip_s": 30.0},
                }
            ),
            encoding="utf-8",
        )

    stale_ts = time.time() - 10 * 86400
    os.utime(old_folder, (stale_ts, stale_ts))

    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)
    handlers_g0 = app.handlers[0]
    hist_cmd = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CommandHandler" and "history" in h.commands)
    cleanup_cmd = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CommandHandler" and "cleanup" in h.commands)
    cb_handler = next(h.callback for h in handlers_g0 if h.__class__.__name__ == "CallbackQueryHandler")

    sent_history_msgs: list[tuple[str, object]] = []
    resent_calls: list[dict] = []

    async def fake_deliver(**kwargs):
        resent_calls.append(kwargs)

    monkeypatch.setattr("bot.telegram_bot.deliver_reel_messages", fake_deliver)

    async def fake_reply(text, **kwargs):
        sent_history_msgs.append((text, kwargs.get("reply_markup")))
        return SimpleNamespace(message_id=600 + len(sent_history_msgs))

    async def _run() -> None:
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(reply_text=fake_reply),
        )
        await hist_cmd(upd, SimpleNamespace(args=[]))
        h_text, h_kb = sent_history_msgs[-1]
        assert "New Track" in h_text and "Old Track" in h_text

        # Send #1 (New Track is newest first)
        send_cb = h_kb.inline_keyboard[0][0].callback_data
        await cb_handler(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=send_cb,
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                ),
            ),
            None,
        )
        assert len(resent_calls) == 1
        assert resent_calls[0]["song"] == "New Track"
        assert resent_calls[0]["look"] == "Noir"

        # Cleanup > 5 days previews ONLY Old Track (2 MB) and confirms deletion
        await cleanup_cmd(upd, SimpleNamespace(args=["5"]))
        c_text, c_kb = sent_history_msgs[-1]
        assert "1 folder(s)" in c_text
        confirm_cb = c_kb.inline_keyboard[0][0].callback_data
        await cb_handler(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=confirm_cb,
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                    edit_message_text=AsyncMock(),
                ),
            ),
            None,
        )
        assert not old_folder.exists()
        assert new_folder.exists()

        # History Del #1 -> Confirm Delete deletes New Track folder
        del_cb = h_kb.inline_keyboard[0][1].callback_data
        del_edits: list[object] = []

        async def _edit_del(txt, **kw):
            del_edits.append((txt, kw.get("reply_markup")))

        await cb_handler(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=del_cb,
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                    edit_message_text=_edit_del,
                ),
            ),
            None,
        )
        del_confirm_cb = del_edits[-1][1].inline_keyboard[0][0].callback_data
        await cb_handler(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=del_confirm_cb,
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                    edit_message_text=AsyncMock(),
                ),
            ),
            None,
        )
        assert not new_folder.exists()

    asyncio.run(_run())


def test_pickmode_autopick_override_skips_picker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    cfg.one_tap.pick_before_render = True
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    text_handler = next(h.callback for h in app.handlers[0] if h.__class__.__name__ == "MessageHandler")
    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 50.0)
    monkeypatch.setattr(
        "bot.telegram_bot.detect_top_candidates_for_picker",
        lambda *_a: (_ for _ in ()).throw(AssertionError("picker should not run on autopick")),
    )

    async def fake_reply(text, **_kw):
        return SimpleNamespace(message_id=701)

    upd = SimpleNamespace(
        effective_user=SimpleNamespace(id=111222),
        effective_chat=SimpleNamespace(id=111222),
        effective_message=SimpleNamespace(text="https://youtu.be/AutoVid9999 autopick", reply_text=fake_reply),
    )
    asyncio.run(text_handler(upd, None))
    assert len(runtime.queued_items) == 1
    assert len(runtime.pending_picks) == 0


def test_multiline_lyrics_submission_and_rerender_keeps_style(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, allowed_ids=[111222])
    store = JobStore(path=tmp_path / "jobs.json")
    runtime = BotRuntime(cfg, job_store=store)
    app = build_application(runtime)

    text_handler = next(h.callback for h in app.handlers[0] if h.__class__.__name__ == "MessageHandler")
    cb_handler = next(h.callback for h in app.handlers[0] if h.__class__.__name__ == "CallbackQueryHandler")
    monkeypatch.setattr("bot.telegram_bot.check_free_disk_gb", lambda *_a: 50.0)
    monkeypatch.setattr("telegram.ext.ExtBot.send_message", AsyncMock(return_value=SimpleNamespace(message_id=802)))

    async def fake_reply(text, **_kw):
        return SimpleNamespace(message_id=801)

    async def _run() -> None:
        msg_text = (
            "https://youtu.be/LyricsSong1 30s style=pop beat notitle\n"
            "నువ్వంటే నాకు ప్రాణం\n"
            "You are my breath"
        )
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=111222),
            effective_chat=SimpleNamespace(id=111222),
            effective_message=SimpleNamespace(text=msg_text, reply_text=fake_reply),
        )
        await text_handler(upd, None)
        assert len(runtime.queued_items) == 1
        queued = runtime.queued_items[0]
        assert queued.overrides["subs"] is True
        assert queued.overrides["sub_style"] == "pop"
        assert queued.overrides["beat"] is True
        assert queued.overrides["notitle"] is True
        assert "నువ్వంటే నాకు ప్రాణం" in queued.overrides["lyrics_text"]

        j = store.get(queued.job_id)
        assert j is not None
        j.status = "completed"
        j.subtitles_requested = True
        store.upsert(j)

        await cb_handler(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=f"solid:{j.job_id}",
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                ),
            ),
            None,
        )
        rerendered = runtime.queued_items[-1]
        assert rerendered.overrides["backdrop"] == "solid"
        assert rerendered.overrides["sub_style"] == "pop"
        assert "నువ్వంటే నాకు ప్రాణం" in rerendered.overrides["lyrics_text"]

    asyncio.run(_run())


def test_photo_upload_and_tap_only_build_card_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        cfg = _make_config(tmp_path)
        store = JobStore(tmp_path / "jobs.json")
        runtime = BotRuntime(cfg, job_store=store)
        app = build_application(runtime)

        msg_handlers = [h for h in app.handlers[0] if h.__class__.__name__ == "MessageHandler"]
        text_handler = msg_handlers[0]
        photo_handler = msg_handlers[1]
        cb_handler = next(h for h in app.handlers[0] if h.__class__.__name__ == "CallbackQueryHandler")

        replies: list[tuple[str, Any]] = []

        async def fake_reply(text: str, **kwargs):
            replies.append((text, kwargs.get("reply_markup")))

        async def fake_download(custom_path: str):
            Path(custom_path).write_bytes(b"FAKEJPEG")

        fake_tg_file = SimpleNamespace(download_to_drive=fake_download)

        async def fake_get_file():
            return fake_tg_file

        # 1. Upload photo without caption -> asks for song name
        await photo_handler.callback(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                effective_chat=SimpleNamespace(id=111222),
                effective_message=SimpleNamespace(
                    photo=[SimpleNamespace(get_file=fake_get_file)],
                    document=None,
                    caption=None,
                    reply_text=fake_reply,
                ),
            ),
            None,
        )
        assert "Photo saved!" in replies[-1][0]
        assert 111222 in runtime.pending_images

        # 2. Send plain song name -> opens tap-only Options Card with Floating subs ON
        await text_handler.callback(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                effective_chat=SimpleNamespace(id=111222),
                effective_message=SimpleNamespace(text="Chuttamalle", reply_text=fake_reply),
            ),
            None,
        )
        assert len(runtime.pending_builds) == 1
        bid, pb = next(iter(runtime.pending_builds.items()))
        assert pb.query_or_url == "Chuttamalle"
        assert pb.overrides["subs"] is True
        assert pb.overrides["sub_pos"] == "float"
        assert "Tap-Only Reel Builder" in replies[-1][0]

        # 3. Tap BeatZoom + Warm Look + Render Now
        edited: list[str] = []

        async def fake_edit(text: str, **_kw):
            edited.append(text)

        for sub_act in ("fmt_post", "tf_te_en", "bzoom", "look_warm", "czoom", "slowmo", "reverb"):
            await cb_handler.callback(
                SimpleNamespace(
                    effective_user=SimpleNamespace(id=111222),
                    callback_query=SimpleNamespace(
                        data=f"bld:{bid}:{sub_act}",
                        message=SimpleNamespace(chat_id=111222),
                        answer=AsyncMock(),
                        edit_message_text=fake_edit,
                    ),
                ),
                None,
            )

        monkeypatch.setattr("telegram.ext.ExtBot.send_message", AsyncMock(return_value=SimpleNamespace(message_id=301)))
        await cb_handler.callback(
            SimpleNamespace(
                effective_user=SimpleNamespace(id=111222),
                callback_query=SimpleNamespace(
                    data=f"bld:{bid}:render",
                    message=SimpleNamespace(chat_id=111222),
                    answer=AsyncMock(),
                    edit_message_text=fake_edit,
                ),
            ),
            None,
        )

        assert len(runtime.queued_items) == 1
        q = runtime.queued_items[0]
        assert q.url == "Chuttamalle"
        assert q.overrides["beat_zoom"] is True
        assert q.overrides["look"] == "Warm Ember"
        assert q.overrides["format_mode"] == "post"
        assert q.overrides["text_format"] == "te_en"
        assert q.overrides["char_zoom"] is True
        assert q.overrides["slowmo"] is True
        assert q.overrides["reverb"] is True
        assert q.overrides["sub_pos"] == "float"
        assert Path(q.overrides["image_path"]).is_file()

    asyncio.run(_run())
