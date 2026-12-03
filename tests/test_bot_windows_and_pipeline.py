"""Tests for window ranking, snapping, title cleaning, Telegram bitrate/retry, and atomic packaging."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from config.constants import REEL_FPS, REEL_HEIGHT, REEL_WIDTH, TMP_ROOT
from core.beat_utils import AUDIO_SAMPLE_RATE
from core.ffmpeg_utils import JobCancelledError, probe_media, run_ffmpeg
from core.pipeline import (
    clean_song_title,
    compute_telegram_video_bitrate_bps,
    encode_telegram_variant,
    run_one_tap,
)
from core.youtube_clipper import YouTubeMetadata, rank_candidate_windows


def test_clean_song_title_rules() -> None:
    assert clean_song_title("Nuvvunte Chaley (Official Video) | Anirudh Ravichander | 4K") == "Nuvvunte Chaley - Anirudh Ravichander"
    assert clean_song_title("Radhimaa - Full Video Song | Sai Abhyankkar | Sony Music South", channel="Sony Music South") == "Radhimaa - Sai Abhyankkar"
    assert clean_song_title("Mellaga [Lyrical] (4K) ft. Guest Singer") == "Mellaga"
    assert clean_song_title("Quiet Cinema (Official Music Video) feat. Someone") == "Quiet Cinema"


def test_rank_windows_without_heatmap_and_with_clear_intro_peak() -> None:
    sr = AUDIO_SAMPLE_RATE
    dur = 180
    rng = np.random.default_rng(12)
    audio = rng.normal(0, 0.005, size=dur * sr).astype(np.float32)
    t = np.linspace(0, dur, dur * sr, endpoint=False, dtype=np.float32)

    # Create two loud sections: 50-80s and 120-150s with silence-to-sound transition right at 50.4s
    for s0, s1, amp in [(50, 80, 0.35), (120, 150, 0.22)]:
        # Leave 49.0..50.4 quiet so phrase transition sits at 50.4s
        start_sample = int((s0 + 0.4) * sr)
        end_sample = s1 * sr
        audio[start_sample:end_sample] += amp * np.sin(2 * np.pi * 240 * t[start_sample:end_sample])
        for b in np.arange(s0 + 0.4, s1, 0.5):
            bi = int(b * sr)
            audio[bi : bi + 300] += amp

    # No heatmap -> Audio Energy Peak only
    cands_audio = rank_candidate_windows(
        duration_s=30.0,
        video_duration_s=float(dur),
        heatmap=None,
        samples=audio,
        sr=sr,
        top_k=5,
    )
    assert 1 <= len(cands_audio) <= 5
    assert cands_audio[0].source == "Audio Energy Peak"
    assert 48.0 <= cands_audio[0].start_s <= 52.0
    for c in cands_audio:
        assert 29.5 <= c.duration_s <= 30.5

    # Heatmap-only with clearly dominant intro peak (>0.85 and well above rest)
    hm_clear = [
        {"start_time": 9, "end_time": 39, "value": 0.96},
        {"start_time": 80, "end_time": 110, "value": 0.35},
    ]
    cands_hm = rank_candidate_windows(
        duration_s=30.0,
        video_duration_s=180.0,
        heatmap=hm_clear,
        samples=None,
        top_k=5,
    )
    assert cands_hm[0].source == "YouTube Most Replayed"
    assert cands_hm[0].start_s <= 12.0  # clear peak allowed even inside first 15%


def test_telegram_bitrate_calculation_and_retry_logic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bps_30 = compute_telegram_video_bitrate_bps(duration_s=30.0, target_mb=45.0, overhead_fraction=0.06)
    # 45 MB * 0.94 * 8 / 30s ≈ 11.8 Mbps
    assert 11_000_000 <= bps_30 <= 12_500_000

    # Create a real 3s synthetic input clip
    src = tmp_path / "src.mp4"
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1080x1920:rate=30:duration=3",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    # Normal target (5 MB for 3s) succeeds on first pass
    tg_ok = tmp_path / "tg_ok.mp4"
    ok, size_bytes, reason = encode_telegram_variant(src, tg_ok, duration_s=3.0, target_mb=5.0, use_nvenc=False)
    assert ok is True
    assert reason == ""
    assert 0 < size_bytes <= 5 * 1024 * 1024
    assert tg_ok.is_file()

    # Force first pass to overshoot, second pass (-15%) to succeed
    tg_retry = tmp_path / "tg_retry.mp4"
    calls: list[int] = []

    def fake_run_ffmpeg(cmd, **_kwargs):
        b_idx = cmd.index("-b:v") + 1
        kbps = int(cmd[b_idx].rstrip("k"))
        calls.append(kbps)
        out_p = Path(cmd[-1])
        # First call writes oversized dummy > 1 MB, second writes 0.5 MB
        size = 2 * 1024 * 1024 if len(calls) == 1 else 512 * 1024
        out_p.write_bytes(b"\x00" * size)

    monkeypatch.setattr("core.pipeline.run_ffmpeg", fake_run_ffmpeg)
    ok2, size2, reason2 = encode_telegram_variant(src, tg_retry, duration_s=3.0, target_mb=1.0, use_nvenc=False)
    assert ok2 is True
    assert len(calls) == 2
    assert calls[1] < calls[0]
    assert size2 == 512 * 1024
    assert reason2 == ""

    # Force BOTH passes to overshoot -> skipped with error reason and file removed
    calls.clear()

    def fake_run_always_big(cmd, **_kwargs):
        calls.append(1)
        Path(cmd[-1]).write_bytes(b"\x00" * (3 * 1024 * 1024))

    monkeypatch.setattr("core.pipeline.run_ffmpeg", fake_run_always_big)
    tg_fail = tmp_path / "tg_fail.mp4"
    ok3, _size3, reason3 = encode_telegram_variant(src, tg_fail, duration_s=3.0, target_mb=1.0, use_nvenc=False)
    assert ok3 is False
    assert len(calls) == 2
    assert not tg_fail.exists()
    assert "exceeded" in reason3.lower()


def test_atomic_packaging_and_failure_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ready_dir = tmp_path / "ready_to_post"
    synth_src = tmp_path / "synth_1080p.mp4"
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=30:duration=13",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=13",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(synth_src),
        ]
    )

    fake_meta = YouTubeMetadata(
        url="https://youtu.be/TestAtomic1",
        video_id="TestAtomic1",
        title="Nuvvunte Chaley (Official Video) | Anirudh | 4K",
        channel="Sony Music South",
        duration_s=13.0,
        max_height=1080,
    )

    # 1. Mid-render failure (cancel_event or download failure) leaves ready_to_post empty
    monkeypatch.setattr("core.pipeline.extract_youtube_info", lambda *_a, **_kw: fake_meta)

    def _boom_dl(*_a, **_kw):
        raise RuntimeError("Simulated mid-pipeline crash")

    monkeypatch.setattr("core.pipeline.download_hq_range", _boom_dl)
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(JobCancelledError):
        run_one_tap(
            "https://youtu.be/TestAtomic1",
            overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10},
            cancel_event=cancel_ev,
        )
    assert not ready_dir.exists() or list(ready_dir.iterdir()) == []

    # Without cancel_event, failure during download still leaves ready_to_post empty
    with pytest.raises(RuntimeError, match="Simulated mid-pipeline crash"):
        run_one_tap(
            "https://youtu.be/TestAtomic1",
            overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10},
        )
    assert not ready_dir.exists() or list(ready_dir.iterdir()) == []

    # 2. Successful run writes complete 5-file package atomically
    def _fake_hq_dl(_url, _s, _e, dest_stem: Path, **_kw):
        import shutil

        out_mp4 = Path(f"{dest_stem}.mp4")
        shutil.copy2(synth_src, out_mp4)
        return out_mp4, 1080, False

    monkeypatch.setattr("core.pipeline.download_hq_range", _fake_hq_dl)
    from datetime import datetime as real_datetime

    class _FixedDatetime:
        @classmethod
        def now(cls):
            return real_datetime(2026, 11, 29, 14, 30, 0)

    monkeypatch.setattr("core.pipeline.datetime", _FixedDatetime)

    res = run_one_tap(
        "https://youtu.be/TestAtomic1",
        overrides={
            "ready_to_post_dir": str(ready_dir),
            "start": "00:01",
            "duration": 10,
            "telegram_target_mb": 45.0,
        },
    )
    assert res.folder_path is not None and res.folder_path.is_dir()
    assert res.reel_path.is_file()
    assert res.telegram_reel_path is not None and res.telegram_reel_path.is_file()
    assert res.cover_path.is_file()
    assert res.caption_path.is_file()
    assert res.info_path.is_file()
    assert res.song == "Nuvvunte Chaley - Anirudh"

    info_json = json.loads(res.info_path.read_text(encoding="utf-8"))
    assert info_json["song"] == "Nuvvunte Chaley - Anirudh"
    assert info_json["url"] == "https://youtu.be/TestAtomic1"
    assert "encoder_used" in info_json

    cap_txt = res.caption_path.read_text(encoding="utf-8")
    assert "Song to search in Instagram: Nuvvunte Chaley - Anirudh" in cap_txt
    assert "Trimmed from:" in cap_txt
    assert "https://youtu.be/TestAtomic1" in cap_txt

    probe = probe_media(res.reel_path)
    assert probe.width == REEL_WIDTH
    assert probe.height == REEL_HEIGHT
    assert abs(probe.fps - REEL_FPS) < 0.2
    assert probe.has_audio is False

    # Second run creates _2 suffix without overwriting
    res2 = run_one_tap(
        "https://youtu.be/TestAtomic1",
        overrides={
            "ready_to_post_dir": str(ready_dir),
            "start": "00:01",
            "duration": 10,
        },
    )
    assert res2.folder_path is not None
    assert res2.folder_path != res.folder_path
    assert res2.folder_path.name.endswith("_2")
    assert [p for p in TMP_ROOT.iterdir() if p.is_dir()] == [] if TMP_ROOT.exists() else True


def test_download_hq_range_falls_back_on_ffmpeg_403(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    from yt_dlp.utils import DownloadError
    from core.youtube_clipper import download_hq_range

    synth_src = tmp_path / "synth_full.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast",
            str(synth_src),
        ]
    )

    seen_has_ranges: list[bool] = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, _urls):
            has_ranges = "download_ranges" in self.opts
            seen_has_ranges.append(has_ranges)
            if has_ranges:
                raise DownloadError("ERROR: ffmpeg exited with code 3436169992")
            out_path = Path(str(self.opts["outtmpl"]).replace("%(ext)s", "mp4"))
            shutil.copy2(synth_src, out_path)

    monkeypatch.setattr("core.youtube_clipper.yt_dlp.YoutubeDL", FakeYDL)
    monkeypatch.setattr("core.youtube_clipper.NETWORK_RETRY_DELAYS_S", (0.0, 0.0))

    dest_stem = tmp_path / "hq_range"
    out_file, height, low_res = download_hq_range("https://youtu.be/Test403", 1.0, 4.0, dest_stem)
    assert True in seen_has_ranges and False in seen_has_ranges
    assert out_file.is_file()
    assert height == 1080
    assert low_res is False
    assert not (tmp_path / "hq_range_full.mp4").exists()


def test_retention_and_visual_polish_pipeline_dry_run_and_cover(tmp_path: Path) -> None:
    from PIL import Image
    from core.ffmpeg_utils import apply_look_variant, load_filter_preset, render_editorial_cover

    preset = apply_look_variant(load_filter_preset(), "warm")
    assert preset["active_look"] == "Warm Ember"

    res = run_one_tap(
        "https://youtu.be/DryRetention1",
        overrides={
            "dry_run": True,
            "ready_to_post_dir": str(tmp_path / "ready"),
            "look": "noir",
            "beat_zoom": True,
            "visualizer": True,
            "hook_text": "auto",
        },
    )
    assert res.dry_run is True
    assert res.hook_text != ""
    assert "scale=w='trunc(iw*(1+0.045*" in res.filter_graph
    assert "showwaves=s=680x40" in res.filter_graph

    cover = tmp_path / "cover.jpg"
    Image.new("RGB", (1080, 1920), (30, 30, 45)).save(cover, format="JPEG")
    out_cover = render_editorial_cover(cover, song_title="Nuvvunte Chaley - Anirudh", watermark_text="@meherr.verse")
    assert out_cover.is_file()
    with Image.open(out_cover) as im:
        assert im.size == (1080, 1920)


def test_photo_song_floating_subtitles_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image
    from core.transcribe import TranscriptionResult, WordTiming

    photo = tmp_path / "sunset.jpg"
    Image.new("RGB", (1200, 1600), (45, 55, 85)).save(photo, format="JPEG")

    audio_only = tmp_path / "song_audio.m4a"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            "-c:a", "aac",
            str(audio_only),
        ]
    )

    monkeypatch.setattr(
        "core.pipeline.search_youtube_songs",
        lambda q, **_kw: [{"url": "https://youtu.be/PhotoSong11", "title": f"{q} - Official", "channel": "Music"}],
    )
    monkeypatch.setattr(
        "core.pipeline.extract_youtube_info",
        lambda url, **_kw: YouTubeMetadata(
            url=url,
            video_id="PhotoSong11",
            title="Chuttamalle - Devara",
            channel="T-Series",
            duration_s=12.0,
            max_height=1080,
            language="te",
        ),
    )

    def _fake_dl_audio(_u, dest_dir: Path, **_kw):
        import shutil
        out = dest_dir / "audio_src.m4a"
        shutil.copy2(audio_only, out)
        return out

    monkeypatch.setattr("core.pipeline.download_audio_for_analysis", _fake_dl_audio)
    monkeypatch.setattr("core.subtitles.LYRICS_CACHE_DIR", tmp_path / "lyrics_cache")
    monkeypatch.setattr(
        "core.subtitles.transcribe_clip_audio",
        lambda *_a, **_kw: TranscriptionResult(
            words=[
                WordTiming("Chuttamalle", 0.2, 1.0, 0.96),
                WordTiming("chukka", 1.1, 1.8, 0.95),
            ],
            language="te",
            language_probability=0.96,
            vad_coverage=0.5,
            mean_word_prob=0.95,
            had_speech=True,
        ),
    )

    res = run_one_tap(
        "Chuttamalle",
        overrides={
            "ready_to_post_dir": str(tmp_path / "ready_to_post"),
            "image_path": str(photo),
            "start": "00:00",
            "duration": 3,
            "subs": True,
            "look": "warm",
        },
    )
    assert res.reel_path.is_file()
    assert res.subtitles_enabled is True
    assert res.subtitle_pos == "float"
    assert res.subtitles_ass_path is not None
    ass_txt = res.subtitles_ass_path.read_text(encoding="utf-8")
    assert "\\move(" in ass_txt
    probe = probe_media(res.reel_path)
    assert probe.width == REEL_WIDTH
    assert probe.height == REEL_HEIGHT
    assert probe.has_audio is False


def test_post_and_square_format_modes_dimensions_and_ass(tmp_path: Path) -> None:
    from core.ffmpeg_utils import build_filter_graph, load_filter_preset
    from core.subtitles import LyricBlock, generate_ass_file

    src = tmp_path / "src_1080p.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast",
            str(src),
        ]
    )

    preset = load_filter_preset()
    for mode_key, exp_w, exp_h in (("post", 1080, 1350), ("square", 1080, 1080)):
        ass_p = tmp_path / f"{mode_key}.ass"
        generate_ass_file(
            [LyricBlock(0, "Test line", 0.2, 1.6)],
            ass_p,
            subpos="float",
            format_mode=mode_key,
        )
        ass_txt = ass_p.read_text(encoding="utf-8")
        assert f"PlayResX: {exp_w}" in ass_txt
        assert f"PlayResY: {exp_h}" in ass_txt

        out_mp4 = tmp_path / f"out_{mode_key}.mp4"
        spec = build_filter_graph(
            preset,
            mode="youtube",
            options={"job_dir": tmp_path, "duration_s": 2.0, "format_mode": mode_key},
        )
        run_ffmpeg(
            [
                "ffmpeg", "-hide_banner", "-y",
                "-i", src.name,
                *[a for s in spec.extra_inputs for a in s],
                "-filter_complex", spec.filter_complex,
                "-map", spec.output_label,
                "-an", "-c:v", "libx264", "-preset", "ultrafast",
                str(out_mp4),
            ],
            cwd=tmp_path,
            total_duration_s=2.0,
        )
        p = probe_media(out_mp4)
        assert (p.width, p.height) == (exp_w, exp_h)


def test_optional_cinema_fx_module_and_ffmpeg_render(tmp_path: Path) -> None:
    from core.cinema_fx import (
        build_reverb_audio_filter,
        build_slowmo_pre_filter,
        pick_slowmo_window,
        remap_time_for_slowmo,
    )
    from core.ffmpeg_utils import build_filter_graph, load_filter_preset

    src = tmp_path / "src_fx.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(src),
        ]
    )

    win = pick_slowmo_window(5.0, beat_times_s=[2.2])
    assert win is not None
    s0, s1, factor = win
    assert remap_time_for_slowmo(s1, s0, s1, factor) > s1
    pre_filter, new_dur = build_slowmo_pre_filter(0.0, 5.0, s0, s1, factor=factor)
    assert new_dur > 5.0

    spec = build_filter_graph(
        load_filter_preset(),
        mode="youtube",
        options={
            "job_dir": tmp_path,
            "duration_s": new_dur,
            "pre_filter": pre_filter,
            "char_zoom": True,
            "char_center": (0.5, 0.42),
        },
    )
    a_chain = build_reverb_audio_filter(0.0, 5.0, out_duration_s=new_dur)
    out_mp4 = tmp_path / "out_fx.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-i", src.name,
            *[a for s in spec.extra_inputs for a in s],
            "-filter_complex", f"{spec.filter_complex};[0:a]{a_chain}[a_rev]",
            "-map", spec.output_label,
            "-map", "[a_rev]",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "128k",
            str(out_mp4),
        ],
        cwd=tmp_path,
        total_duration_s=new_dur,
    )
    p = probe_media(out_mp4)
    assert (p.width, p.height) == (1080, 1920)
    assert p.has_audio is True
    assert p.duration > 5.5


def test_photo_quote_mode_disables_subtitles_and_renders_quote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    photo = tmp_path / "quote_bg.jpg"
    Image.new("RGB", (1080, 1350), (25, 30, 50)).save(photo, format="JPEG")

    monkeypatch.setattr(
        "core.pipeline.extract_youtube_info",
        lambda url, **_kw: YouTubeMetadata(
            url=url,
            video_id="QuoteVid1",
            title="Ambient Theme",
            channel="Music",
            duration_s=30.0,
            max_height=1080,
        ),
    )

    res = run_one_tap(
        "https://youtu.be/QuoteVid1",
        overrides={
            "ready_to_post_dir": str(tmp_path / "ready"),
            "image_path": str(photo),
            "format_mode": "post",
            "quote_text": "Silence speaks when words fail.",
            "start": "00:00",
            "duration": 3,
            "subs": True,
        },
    )
    assert res.subtitles_enabled is False
    assert res.subtitles_requested is False
    assert res.reel_path.is_file()
    p = probe_media(res.reel_path)
    assert (p.width, p.height) == (1080, 1350)
