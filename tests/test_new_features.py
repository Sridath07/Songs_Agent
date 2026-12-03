"""Tests for vocals-first ASR enhancement, LRCLIB query cleaning, /fixsubs, and beat slideshow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bot.telegram_bot import PendingBuild, _format_build_card
from core.ffmpeg_utils import probe_media, run_ffmpeg
from core.pipeline import _compute_beat_slideshow_cuts, reburn_subtitles_fast
from core.subtitles import _build_lyrics_queries
from core.transcribe import enhance_vocals_for_asr


def test_build_lyrics_queries_strips_noise() -> None:
    queries = _build_lyrics_queries("Falaknuma Das - Arerey Manasa Lyric (4K Official Video)")
    assert any("Arerey Manasa" in q and "Lyric" not in q and "4K" not in q for q in queries)
    assert any(q.lower() == "arerey manasa" for q in queries)


def test_enhance_vocals_for_asr_produces_wav(tmp_path: Path) -> None:
    raw_wav = tmp_path / "raw.wav"
    out_wav = tmp_path / "enhanced.wav"
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_f32le",
            str(raw_wav),
        ]
    )
    res = enhance_vocals_for_asr(raw_wav, out_wav)
    assert res == out_wav
    assert out_wav.is_file()
    assert out_wav.stat().st_size > 1000


def test_compute_beat_slideshow_cuts_snaps_to_beats() -> None:
    cuts = _compute_beat_slideshow_cuts(
        image_count=3,
        duration_s=30.0,
        beat_times_s=[5.0, 9.6, 15.0, 20.4, 25.0],
    )
    assert len(cuts) == 2
    assert cuts[0] == pytest.approx(9.6, abs=0.05)
    assert cuts[1] == pytest.approx(20.4, abs=0.05)


def test_reburn_subtitles_fast_uses_cached_nosubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "fixsubs_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("core.pipeline.FIXSUBS_CACHE_DIR", cache_dir)
    monkeypatch.setattr("core.subtitles.LYRICS_CACHE_DIR", tmp_path / "lyrics_cache")

    job_id = "abc1234567"
    nosubs_mp4 = cache_dir / f"{job_id}.mp4"
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1080x1350:r=30:d=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(nosubs_mp4),
        ]
    )

    folder = tmp_path / "ready_to_post" / "2026-11-29_2300_Test_Song"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cover.jpg").write_bytes(b"jpg")
    (folder / "caption.txt").write_text("cap", encoding="utf-8")
    (folder / "info.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "format_mode": "post",
                "title": "Test Song",
                "song": "Test Song",
                "url": "https://youtu.be/Test123",
                "chosen_window": {"start_s": 10.0, "end_s": 13.0, "score": 1.0, "source": "Test", "reason": "Test"},
                "durations": {"source_s": 60.0, "clip_s": 3.0},
                "subtitles": {"style": "gold", "subpos": "float", "offset": 0.0, "language": "te"},
                "preset": {"backdrop": "blur"},
                "overrides": {},
            }
        ),
        encoding="utf-8",
    )
    (folder / "subtitles.json").write_text(
        json.dumps(
            {
                "blocks": [
                    {"index": 0, "telugu": "పాత పదాలు", "english": "", "start_s": 0.2, "end_s": 2.6, "words": []}
                ]
            }
        ),
        encoding="utf-8",
    )

    res = reburn_subtitles_fast(folder, "కొత్త పదాలు", style="pop")
    assert res.reel_path.is_file()
    info = probe_media(res.reel_path)
    assert info.width == 1080
    assert info.height == 1350
    assert "కొత్త పదాలు" in (folder / "subtitles.txt").read_text(encoding="utf-8")
    assert res.subtitle_style == "pop"


def test_build_card_shows_multi_photo_count() -> None:
    pb = PendingBuild(
        build_id="b1",
        chat_id=1,
        user_id=1,
        query_or_url="Arerey Manasa",
        overrides={"format_mode": "post"},
        image_path="a.jpg",
        image_paths=["a.jpg", "b.jpg", "c.jpg"],
    )
    text, _kb = _format_build_card(pb)
    assert "3 Photos (Beat Crossfade)" in text
    assert "Post 4:5" in text
