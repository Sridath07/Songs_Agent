"""Comprehensive tests for final audio-first, styled, confidence-gated, lyrics-cached subtitles."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.ffmpeg_utils import job_temp_dir, run_ffmpeg
from core.pipeline import run_one_tap
from core.subtitle_style import (
    resolve_subtitle_fonts,
    run_subtitle_selftest,
    stage_subtitle_fonts,
)
from core.subtitles import (
    LyricBlock,
    chunk_words_into_phrases,
    compute_subtitle_confidence,
    crosscheck_with_youtube_captions,
    download_best_caption_file,
    force_align_lyrics,
    generate_ass_file,
    load_lyrics_cache,
    parse_json3_captions,
    prepare_clip_subtitles,
    save_lyrics_cache,
    select_caption_track,
    shift_lyric_timings,
    split_telugu_grapheme_clusters,
)
from core.transcribe import (
    TranscriptionResult,
    WordTiming,
    transcribe_clip_audio,
)
from core.youtube_clipper import YouTubeMetadata


def test_select_caption_track_prefers_manual_and_language(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lang, src = select_caption_track(
        subtitles={"en": [{}], "te-IN": [{}]},
        automatic_captions={"te": [{}], "en": [{}]},
        original_language="te",
    )
    assert src == "manual"
    assert lang == "te-IN"

    lang2, src2 = select_caption_track(
        subtitles={"fr": [{}], "en-US": [{}]},
        automatic_captions={"te": [{}]},
        original_language="te",
    )
    assert src2 == "manual"
    assert lang2 == "en-US"

    assert select_caption_track({}, {}, "te") == (None, "")

    sample_json3 = json.dumps(
        {"events": [{"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "నమస్తే"}]}]}
    )

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, _urls):
            assert self.opts["skip_download"] is True
            out_path = Path(str(self.opts["outtmpl"]).replace("%(ext)s", "te.json3"))
            out_path.write_text(sample_json3, encoding="utf-8")

    monkeypatch.setattr("core.subtitles.yt_dlp.YoutubeDL", FakeYDL)
    cap_p, k_src, k_lang = download_best_caption_file(
        "https://youtu.be/TestCap",
        tmp_path,
        subtitles={"te": [{}]},
        automatic_captions={},
        original_language="te",
    )
    assert cap_p is not None and k_src == "manual" and k_lang == "te"
    assert parse_json3_captions(cap_p.read_text(encoding="utf-8"))[0].telugu == "నమస్తే"


def test_phrase_chunking_pauses_limits_overlap_leadin_and_emphasis() -> None:
    words = [
        WordTiming("First", 0.50, 0.70, 0.9),
        WordTiming("phrase", 0.75, 1.00, 0.9),
        WordTiming("held", 1.05, 1.75, 0.9),  # > 0.6s -> emphasized
        # Pause > 0.35s here
        WordTiming("One", 2.40, 2.55, 0.9),
        WordTiming("two", 2.60, 2.75, 0.9),
        WordTiming("three", 2.80, 2.95, 0.9),
        WordTiming("four", 3.00, 3.15, 0.9),
        WordTiming("five", 3.20, 3.35, 0.9),
        WordTiming("six", 3.40, 3.55, 0.9),
        WordTiming("seven", 3.60, 4.10, 0.9),  # exceeds max 6 words -> new phrase, >0.4s last -> emphasized
        # Identical hallucinated repeat right next
        WordTiming("seven", 4.50, 4.70, 0.9),
    ]
    phrases = chunk_words_into_phrases(words, clip_duration_s=10.0)
    assert len(phrases) == 3  # repeat collapsed
    assert phrases[0].start_s == pytest.approx(0.42, abs=0.02)  # 80ms lead-in
    assert phrases[0].end_s == pytest.approx(1.90, abs=0.02)  # 150ms hold
    assert phrases[0].words[-1].emphasized is True
    assert phrases[1].telugu == "One two three four five six"
    assert phrases[2].telugu == "seven"
    assert (phrases[2].end_s - phrases[2].start_s) >= 0.80  # min display time
    assert phrases[2].words[0].emphasized is True
    for i in range(len(phrases) - 1):
        assert phrases[i].end_s < phrases[i + 1].start_s  # no overlaps


def test_telugu_grapheme_clusters_regex_safe() -> None:
    sample = "ప్రేమతో క్షమించు నమస్తే"
    clusters = split_telugu_grapheme_clusters(sample)
    assert "".join(clusters) == sample
    assert clusters[0] == "ప్రే"


def test_crosscheck_uses_caption_spelling_only_when_similar_never_caption_timing() -> None:
    phrases = [
        LyricBlock(
            index=0,
            telugu="hello dark sky",
            start_s=2.0,
            end_s=5.0,
            words=[
                WordTiming("hello", 2.1, 2.8, 0.7),
                WordTiming("dark", 2.9, 3.7, 0.7),
                WordTiming("sky", 3.8, 4.8, 0.7),
            ],
            confidence=0.7,
        ),
        LyricBlock(
            index=1,
            telugu="completely different random",
            start_s=6.0,
            end_s=9.0,
            words=[
                WordTiming("completely", 6.1, 7.0, 0.8),
                WordTiming("different", 7.1, 8.0, 0.8),
                WordTiming("random", 8.1, 8.9, 0.8),
            ],
            confidence=0.8,
        ),
    ]
    # Wrong caption timestamps (99s, 100s) MUST NOT replace Whisper timestamps!
    caps = [
        LyricBlock(0, "Hello Dark Sky!", start_s=99.0, end_s=105.0),
        LyricBlock(1, "Something else entirely", start_s=110.0, end_s=115.0),
    ]
    checked, sim = crosscheck_with_youtube_captions(phrases, caps, similarity_threshold=0.75)
    assert sim is not None
    assert checked[0].telugu == "Hello Dark Sky!"
    assert checked[0].start_s == 2.0
    assert checked[0].end_s == 5.0
    assert checked[0].words[0].start_s == pytest.approx(2.1, abs=0.05)
    # Dissimilar phrase keeps Whisper text
    assert checked[1].telugu == "completely different random"


def test_confidence_scoring_and_gating_and_instrumental() -> None:
    high_tr = TranscriptionResult(
        words=[WordTiming("sing", 0.5, 1.0, 0.92)],
        language="te",
        language_probability=0.95,
        vad_coverage=0.45,
        mean_word_prob=0.92,
        had_speech=True,
    )
    assert compute_subtitle_confidence(high_tr, caption_similarity=0.9) >= 85

    low_tr = TranscriptionResult(
        words=[WordTiming("hmm", 0.5, 1.0, 0.25)],
        language="te",
        language_probability=0.35,
        vad_coverage=0.05,
        mean_word_prob=0.25,
        had_speech=True,
    )
    assert compute_subtitle_confidence(low_tr, caption_similarity=0.2) < 60

    no_speech = TranscriptionResult(words=[], had_speech=False)
    assert compute_subtitle_confidence(no_speech) == 0


def test_lyrics_alignment_difflib_keeps_exact_text_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure stable_whisper import falls back cleanly to difflib alignment
    monkeypatch.setitem(sys.modules, "stable_whisper", None)
    user_blocks = [
        LyricBlock(0, "నువ్వంటే నాకు ప్రాణం", "You are my very breath"),
        LyricBlock(1, "మౌనం కూడా పాటైంది", "Even silence became a song"),
    ]
    tr = TranscriptionResult(
        words=[
            WordTiming("nuvvante", 1.2, 1.8, 0.7),
            WordTiming("naaku", 1.9, 2.5, 0.7),
            WordTiming("mounam", 6.0, 6.8, 0.7),
            WordTiming("paataindi", 6.9, 7.6, 0.7),
        ],
        had_speech=True,
    )
    aligned = force_align_lyrics(user_blocks, wav_path=None, transcription=tr, clip_duration_s=15.0)
    assert [b.telugu for b in aligned] == ["నువ్వంటే నాకు ప్రాణం", "మౌనం కూడా పాటైంది"]
    assert [b.english for b in aligned] == ["You are my very breath", "Even silence became a song"]
    assert aligned[0].words and aligned[1].words

    cache_file = save_lyrics_cache("Nuvvunte Chaley", clip_start_s=60.0, clip_duration_s=15.0, blocks=aligned, cache_dir=tmp_path)
    assert cache_file is not None and cache_file.is_file()

    reused, exact_win = load_lyrics_cache("Nuvvunte Chaley", clip_start_s=60.0, clip_duration_s=15.0, cache_dir=tmp_path)
    assert exact_win is True
    assert reused is not None and [b.telugu for b in reused] == ["నువ్వంటే నాకు ప్రాణం", "మౌనం కూడా పాటైంది"]


def test_ass_generation_placement_safezone_styles_offset_and_render(tmp_path: Path) -> None:
    blk = LyricBlock(
        0,
        "నువ్వంటే నాకు ప్రాణం",
        "You are my very breath",
        1.0,
        3.5,
        words=[
            WordTiming("నువ్వంటే", 1.0, 1.7, 0.9),
            WordTiming("నాకు", 1.7, 2.4, 0.9),
            WordTiming("ప్రాణం", 2.4, 3.3, 0.9, emphasized=True),
        ],
    )
    shifted = shift_lyric_timings([blk], 0.3)
    assert shifted[0].start_s == pytest.approx(1.3, abs=0.01)

    for style_name in ("gold", "pop", "neon", "minimal"):
        ass_p = tmp_path / f"{style_name}.ass"
        generate_ass_file(
            shifted,
            ass_p,
            style=style_name,  # type: ignore[arg-type]
            subpos="below",
            song_title="Nuvvunte Chaley - Anirudh",
            beat_pulse=True,
            beat_times_s=[1.8, 2.0, 2.5],  # rate-limited >=0.4s apart
            backdrop="solid",
        )
        txt = ass_p.read_text(encoding="utf-8-sig")
        assert "PlayResX: 1080" in txt
        assert "PlayResY: 1920" in txt
        assert "TopTitle" in txt
        if style_name != "minimal":
            assert "Dialogue: 0," in txt  # glow layer
        if style_name == "gold":
            assert "&H006BC7F5&" in txt
            assert r"\1a&H80&" in txt
        elif style_name == "neon":
            assert "&H00FFF000&" in txt
            assert "&H00D53EFF&" in txt

        # Verify below-mode placement stays strictly inside x 60..960 and y 1300..1500 (never bottom 420px)
        for m_pos in re.finditer(r"\\(?:pos|move)\((\d+),(\d+)", txt):
            x_val = int(m_pos.group(1))
            y_val = int(m_pos.group(2))
            if y_val < 500:
                continue  # top title overlay (y 300-420)
            assert 60 <= x_val <= 960
            assert 1300 <= y_val <= 1500

        # FFmpeg ass filter renders a non-blank frame for ALL four styles
        with job_temp_dir(f"rnd_{style_name}") as jdir:
            stage_subtitle_fonts(jdir)
            shutil.copy2(ass_p, jdir / "sub.ass")
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=3.0",
                    "-vf", "ass=filename=sub.ass:fontsdir=fonts,format=rgb24",
                    "-ss", "2.0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                cwd=str(jdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                shell=False,
            )
            assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
            arr = np.frombuffer(proc.stdout, dtype=np.uint8)
            assert arr.size > 0 and int(np.max(arr)) > 40

    # Self-test runs and saves logs/subtitle_selftest.png
    ok, _msg = run_subtitle_selftest()
    assert ok is True


def test_font_bundle_fallback_when_assets_missing(tmp_path: Path) -> None:
    empty_assets = tmp_path / "missing_fonts"
    te_fam, en_fam, _it_fam, files = resolve_subtitle_fonts(empty_assets)
    assert te_fam  # falls back to Nirmala UI / Gautami
    assert en_fam  # falls back to Segoe UI / Georgia
    assert isinstance(files, list)


def test_whisper_oom_fallback_and_gpu_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 64)

    loaded_calls: list[tuple[str, str, str]] = []
    deleted_models = 0
    cache_emptied = 0

    class FakeModel:
        def __init__(self, name: str, device: str, compute_type: str):
            loaded_calls.append((name, device, compute_type))
            if name == "large-v3":
                raise RuntimeError("CUDA out of memory allocating tensor")
            if name == "medium" and device == "cuda":
                raise RuntimeError("CUDA out of memory on medium")

        def transcribe(self, *_a, **_kw):
            seg = SimpleNamespace(
                start=0.5,
                end=2.5,
                no_speech_prob=0.05,
                compression_ratio=1.1,
                words=[SimpleNamespace(word="hello", start=0.6, end=1.2, probability=0.92)],
            )
            info = SimpleNamespace(language="en", language_probability=0.98)
            return iter([seg]), info

        def __del__(self):
            nonlocal deleted_models
            deleted_models += 1

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: _inc_cache(),
        )
    )

    def _inc_cache():
        nonlocal cache_emptied
        cache_emptied += 1

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    res = transcribe_clip_audio(wav, language="en", clip_duration_s=10.0)
    assert loaded_calls == [
        ("large-v3", "cuda", "int8_float16"),
        ("medium", "cuda", "int8_float16"),
        ("medium", "cpu", "int8"),
    ]
    assert res.model_used == "medium"
    assert res.device_used == "cpu"
    assert len(res.words) == 1
    assert deleted_models >= 1
    assert cache_emptied >= 1


def test_pipeline_final_subtitle_modes_files_and_message4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ready_dir = tmp_path / "ready_to_post"
    synth_src = tmp_path / "synth_1080p.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(synth_src),
        ]
    )

    def _fake_hq_dl(_url, _s, _e, dest_stem: Path, **_kw):
        out_mp4 = Path(f"{dest_stem}.mp4")
        shutil.copy2(synth_src, out_mp4)
        return out_mp4, 1080, False

    monkeypatch.setattr("core.pipeline.download_hq_range", _fake_hq_dl)
    meta = YouTubeMetadata(
        url="https://youtu.be/FinalSub123",
        video_id="FinalSub123",
        title="Final Song - Singer",
        channel="Music",
        duration_s=12.0,
        max_height=1080,
        language="te",
    )
    monkeypatch.setattr("core.pipeline.extract_youtube_info", lambda *_a, **_kw: meta)
    monkeypatch.setattr("core.subtitles.LYRICS_CACHE_DIR", tmp_path / "lyrics_cache")

    # 1. Subtitles OFF -> no ass filter, no subtitle files
    res_off = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10, "subs": False},
    )
    assert "ass=" not in res_off.filter_graph
    assert res_off.subtitles_status == "off"
    assert res_off.subtitles_ass_path is None

    # 2. Low-confidence skip unless subs! forces it
    low_tr = TranscriptionResult(
        words=[WordTiming("blur", 1.0, 2.0, 0.25)],
        language="te",
        language_probability=0.35,
        vad_coverage=0.06,
        mean_word_prob=0.25,
        had_speech=True,
    )
    monkeypatch.setattr("core.subtitles.transcribe_clip_audio", lambda *_a, **_kw: low_tr)
    res_skip = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10, "subs": True},
    )
    assert res_skip.subtitles_enabled is False
    assert "Subtitles skipped: low confidence" in res_skip.subtitles_status
    assert "ass=" not in res_skip.filter_graph

    # subs! forces burning
    res_force = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10, "subs": True, "force_subs": True, "sub_style": "neon"},
    )
    assert res_force.subtitles_enabled is True
    assert "style neon" in res_force.subtitles_status
    assert res_force.subtitles_ass_path and res_force.subtitles_ass_path.is_file()
    assert res_force.subtitles_json_path and res_force.subtitles_json_path.is_file()
    assert res_force.subtitles_txt_path and res_force.subtitles_txt_path.is_file()
    assert res_force.filter_graph.find("noise=alls=") < res_force.filter_graph.find("ass=filename=subtitles.ass")

    # 3. Instrumental / no speech -> graceful status, no subtitles
    monkeypatch.setattr("core.subtitles.transcribe_clip_audio", lambda *_a, **_kw: TranscriptionResult(words=[], had_speech=False))
    res_inst = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10, "subs": True},
    )
    assert res_inst.subtitles_enabled is False
    assert res_inst.subtitles_status == "not added (no singing detected in this part)"

    # 4. Lyrics mode saves lyrics_cache and second run reuses cache
    res_lyr = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={
            "ready_to_post_dir": str(ready_dir),
            "start": "00:01",
            "duration": 10,
            "lyrics_text": "నువ్వంటే నాకు ప్రాణం\nYou are my breath",
            "sub_style": "gold",
        },
    )
    assert res_lyr.subtitles_enabled is True
    assert res_lyr.subtitles_status == "on (your lyrics, aligned to the audio, style gold)"
    info_lyr = json.loads(res_lyr.info_path.read_text(encoding="utf-8"))
    assert info_lyr["subtitles"]["style"] == "gold"
    assert info_lyr["subtitles"]["mode"] == "lyrics"

    # Re-run without pasting lyrics -> reuses cache automatically
    res_cache = run_one_tap(
        "https://youtu.be/FinalSub123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 10, "subs": True},
    )
    assert res_cache.subtitles_enabled is True
    assert "(lyrics from your earlier upload)" in res_cache.subtitles_status


def test_missing_faster_whisper_graceful_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "aud.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 64)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    from core.transcribe import SubtitleComponentMissingError

    with pytest.raises(SubtitleComponentMissingError):
        transcribe_clip_audio(wav)

    # Full pipeline with faster-whisper missing degrades cleanly when subs requested in auto mode
    ready_dir = tmp_path / "ready_to_post"
    synth_src = tmp_path / "synth_no_wh.mp4"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=11",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=11",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(synth_src),
        ]
    )
    monkeypatch.setattr(
        "core.pipeline.download_hq_range",
        lambda _u, _s, _e, dest_stem, **_kw: (Path(shutil.copy2(synth_src, Path(f"{dest_stem}.mp4"))), 1080, False),
    )
    meta = YouTubeMetadata(
        url="https://youtu.be/NoWh123",
        video_id="NoWh123",
        title="No Whisper Song",
        channel="Music",
        duration_s=11.0,
        max_height=1080,
        language="en",
    )
    monkeypatch.setattr("core.pipeline.extract_youtube_info", lambda *_a, **_kw: meta)
    monkeypatch.setattr("core.subtitles.LYRICS_CACHE_DIR", tmp_path / "lyrics_cache")

    res = run_one_tap(
        "https://youtu.be/NoWh123",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 9, "subs": True},
    )
    assert res.reel_path.is_file()
    assert res.subtitles_enabled is False
    assert "not installed" in res.subtitles_status


def test_video_only_hq_range_fetches_audio_for_subtitles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When hq_range.mp4 is video-only (no audio stream), pipeline fetches ranged audio for subtitles."""
    ready_dir = tmp_path / "ready_to_post"
    video_only = tmp_path / "video_only.mp4"
    audio_only = tmp_path / "audio_only.m4a"
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=11",
            "-c:v", "libx264", "-preset", "ultrafast", "-an",
            str(video_only),
        ]
    )
    run_ffmpeg(
        [
            "ffmpeg", "-hide_banner", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=11",
            "-c:a", "aac",
            str(audio_only),
        ]
    )

    monkeypatch.setattr(
        "core.pipeline.download_hq_range",
        lambda _u, _s, _e, dest_stem, **_kw: (Path(shutil.copy2(video_only, Path(f"{dest_stem}.mp4"))), 1080, False),
    )
    dl_audio_calls: list[tuple[float | None, float | None]] = []

    def fake_dl_audio(_u, dest_dir: Path, start_s=None, end_s=None, **_kw):
        dl_audio_calls.append((start_s, end_s))
        out = dest_dir / "audio_src.m4a"
        shutil.copy2(audio_only, out)
        return out

    monkeypatch.setattr("core.pipeline.download_audio_for_analysis", fake_dl_audio)
    monkeypatch.setattr(
        "core.pipeline.extract_youtube_info",
        lambda *_a, **_kw: YouTubeMetadata(
            url="https://youtu.be/DashOnly1",
            video_id="DashOnly1",
            title="Dash Video Only",
            channel="Music",
            duration_s=11.0,
            max_height=1080,
            language="te",
        ),
    )
    monkeypatch.setattr("core.subtitles.LYRICS_CACHE_DIR", tmp_path / "lyrics_cache")
    monkeypatch.setattr(
        "core.subtitles.transcribe_clip_audio",
        lambda *_a, **_kw: TranscriptionResult(
            words=[WordTiming("hello", 1.0, 2.0, 0.95)],
            language="te",
            language_probability=0.95,
            vad_coverage=0.45,
            mean_word_prob=0.95,
            had_speech=True,
        ),
    )

    res = run_one_tap(
        "https://youtu.be/DashOnly1",
        overrides={"ready_to_post_dir": str(ready_dir), "start": "00:01", "duration": 9, "subs": True},
    )
    assert len(dl_audio_calls) == 1
    assert res.subtitles_enabled is True
    assert "ass=filename=subtitles.ass" in res.filter_graph


def test_transcribe_passes_numpy_array_for_real_wav_bypassing_pyav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy.io import wavfile

    wav = tmp_path / "real_16k.wav"
    samples = np.linspace(-0.25, 0.25, 16000, dtype=np.float32)
    wavfile.write(str(wav), 16000, samples)

    received_inputs: list[object] = []

    class FakeModel:
        def __init__(self, _name: str, device: str, compute_type: str):
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, audio, **_kw):
            received_inputs.append(audio)
            seg = SimpleNamespace(
                start=0.1,
                end=0.9,
                no_speech_prob=0.02,
                compression_ratio=1.0,
                words=[SimpleNamespace(word="test", start=0.1, end=0.5, probability=0.95)],
            )
            return iter([seg]), SimpleNamespace(language="en", language_probability=0.99)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0))

    res = transcribe_clip_audio(wav, language="en", clip_duration_s=1.0)
    assert len(received_inputs) == 1
    assert isinstance(received_inputs[0], np.ndarray)
    assert received_inputs[0].dtype == np.float32
    assert received_inputs[0].shape == (16000,)
    assert res.had_speech is True
    assert [w.word for w in res.words] == ["test"]


def test_transcribe_retries_without_vad_when_vad_filters_singing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = tmp_path / "song.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 64)

    vad_calls: list[bool] = []

    class FakeModel:
        def __init__(self, _name: str, device: str, compute_type: str):
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, _audio, **kw):
            use_vad = bool(kw.get("vad_filter"))
            vad_calls.append(use_vad)
            if use_vad:
                return iter([]), SimpleNamespace(language="te", language_probability=0.9)
            seg = SimpleNamespace(
                start=0.2,
                end=1.8,
                no_speech_prob=0.65,
                compression_ratio=1.2,
                text="Nuvvunte chaley",
                words=[],
            )
            return iter([seg]), SimpleNamespace(language="te", language_probability=0.92)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0))

    res = transcribe_clip_audio(wav, language=None, clip_duration_s=5.0)
    assert vad_calls == [True, False]
    assert res.had_speech is True
    assert [w.word for w in res.words] == ["Nuvvunte", "chaley"]


def test_prepare_subtitles_ignores_en_metadata_and_falls_back_to_captions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"dummy")
    monkeypatch.setattr("core.subtitles.extract_clip_audio_wav", lambda *_a, **_kw: (tmp_path / "a.wav", 0.0))
    monkeypatch.setattr("core.subtitles.fetch_online_lyrics", lambda *_a, **_kw: ([], ""))

    seen_langs: list[object] = []

    def _fake_transcribe(**kw):
        seen_langs.append(kw.get("language"))
        return TranscriptionResult(words=[], had_speech=False)

    monkeypatch.setattr("core.subtitles.transcribe_clip_audio", _fake_transcribe)
    monkeypatch.setattr(
        "core.subtitles.fetch_and_slice_youtube_captions",
        lambda *_a, **_kw: (
            [LyricBlock(0, "Vachindamma", "", 10.5, 13.0)],
            "manual",
            "te",
            "ok",
        ),
    )

    prep = prepare_clip_subtitles(
        job_dir=tmp_path,
        source_media=src,
        url="https://youtu.be/TestCapFB1",
        song="Vachindamma",
        clip_start_s=10.0,
        clip_duration_s=15.0,
        source_trim_offset_s=0.0,
        metadata_language="en",
        subtitles_dict={"te": [{}]},
        cache_dir=tmp_path / "cache",
    )
    assert seen_langs == [None]
    assert prep.enabled is True
    assert prep.source == "youtube_captions_fallback"
    assert prep.blocks[0].telugu == "Vachindamma"
    assert prep.blocks[0].start_s == pytest.approx(0.5, abs=0.05)


def test_five_language_indic_detection_and_transliteration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.indic_text import detect_indic_script, has_any_indic_script, transliterate_indic_to_latin

    assert has_any_indic_script("తెలుగు") and detect_indic_script("తెలుగు") == "te"
    assert has_any_indic_script("हिन्दी") and detect_indic_script("हिन्दी") == "hi"
    assert has_any_indic_script("தமிழ்") and detect_indic_script("தமிழ்") == "ta"
    assert has_any_indic_script("മലയാളം") and detect_indic_script("മലയാളം") == "ml"
    assert not has_any_indic_script("English only")

    te_lat = transliterate_indic_to_latin("నమస్తే")
    hi_lat = transliterate_indic_to_latin("नमस्ते")
    assert "namast" in te_lat.lower()
    assert "namast" in hi_lat.lower()

    # Verify prepare_clip_subtitles with text_format="te_en" forces language="te" & transliterates output
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"dummy")
    monkeypatch.setattr("core.subtitles.extract_clip_audio_wav", lambda *_a, **_kw: (tmp_path / "a.wav", 0.0))
    monkeypatch.setattr("core.subtitles.fetch_online_lyrics", lambda *_a, **_kw: ([], ""))

    seen_langs: list[object] = []

    def _fake_tr(**kw):
        seen_langs.append(kw.get("language"))
        return TranscriptionResult(
            words=[WordTiming("నమస్తే", 0.5, 1.5, 0.95)],
            language="te",
            language_probability=0.95,
            vad_coverage=0.45,
            mean_word_prob=0.95,
            had_speech=True,
        )

    monkeypatch.setattr("core.subtitles.transcribe_clip_audio", _fake_tr)
    prep = prepare_clip_subtitles(
        job_dir=tmp_path,
        source_media=src,
        url="https://youtu.be/TestTeEn1",
        song="Song",
        clip_start_s=0.0,
        clip_duration_s=5.0,
        source_trim_offset_s=0.0,
        text_format="te_en",
        cache_dir=tmp_path / "cache",
    )
    assert seen_langs == ["te"]
    assert prep.enabled is True
    assert "namast" in prep.blocks[0].telugu.lower()


def test_fetch_online_lyrics_lrclib_synced_avoids_whisper_gibberish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.subtitles import _parse_lrc_lyrics

    parsed = _parse_lrc_lyrics("[00:10.00] చుట్టమల్లే చుట్టేస్తాంది\n[00:14.50] ఊరికే ఉండదు కాసేపు")
    assert len(parsed) == 2
    assert parsed[0].telugu == "చుట్టమల్లే చుట్టేస్తాంది"
    assert parsed[0].start_s == 10.0

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"dummy")
    monkeypatch.setattr(
        "core.subtitles.fetch_online_lyrics",
        lambda *_a, **_kw: (
            [LyricBlock(0, "చుట్టమల్లే చుట్టేస్తాంది", "", 0.5, 4.0)],
            "synced",
        ),
    )

    def _fail_if_whisper_called(**_kw):
        raise AssertionError("Whisper should not be called when synced LRCLIB lyrics exist")

    monkeypatch.setattr("core.subtitles.transcribe_clip_audio", _fail_if_whisper_called)

    prep = prepare_clip_subtitles(
        job_dir=tmp_path,
        source_media=src,
        url="https://youtu.be/TestLrc1",
        song="Chuttamalle",
        clip_start_s=10.0,
        clip_duration_s=15.0,
        source_trim_offset_s=0.0,
        text_format="te_en",
        cache_dir=tmp_path / "cache",
    )
    assert prep.enabled is True
    assert prep.source == "lrclib_synced"
    assert "chuttamall" in prep.blocks[0].telugu.lower()
