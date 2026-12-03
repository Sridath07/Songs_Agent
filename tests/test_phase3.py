"""Phase 3 tests: Telugu+English ASS subtitles, grapheme wrapping, shaping check, and CLI."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from cli import main as cli_main
from config.constants import REEL_FPS, REEL_HEIGHT, REEL_WIDTH, TMP_ROOT
from core.continuous_clipper import ContinuousClipConfig, find_famous_song_window, render_famous_continuous_reel
from core.ffmpeg_utils import probe_media
from core.silent_builder import SilentReelConfig, build_silent_reel
from core.subtitles import (
    LyricBlock,
    _wrap_latin_lines,
    check_telugu_ass_shaping,
    generate_ass_file,
    parse_lyric_blocks,
    shift_lyric_timings,
    slice_captions_for_window,
    split_telugu_grapheme_clusters,
    wrap_telugu_lines,
)
from core.youtube_clipper import YouTubeMetadata


def test_telugu_grapheme_clusters_never_split() -> None:
    word = "ప్రేమతో"  # contains conjunct ప్ర + ే + మ + త + ో
    clusters = split_telugu_grapheme_clusters(word)
    # Rejoining clusters must equal original word exactly, and conjuncts stay intact
    assert "".join(clusters) == word
    assert clusters[0] == "ప్రే"

    long_te = "నువ్వంటే నాకు ప్రాణం మౌనం కూడా పాటైంది రాత్రి వెన్నెలలో నిశ్శబ్దం మాట్లాడింది"
    lines = wrap_telugu_lines(long_te, max_chars_per_line=20, max_lines=2)
    assert 1 <= len(lines) <= 2
    for ln in lines:
        assert not ln.startswith("\u0C4D")  # never starts with orphaned virama


def test_parse_lyric_blocks_and_shift() -> None:
    raw = """నువ్వంటే నాకు ప్రాణం
You are my very breath

[00:04.50 - 00:08.00] మౌనం కూడా పాటైంది
Even silence became a song
"""
    blocks = parse_lyric_blocks(raw, default_duration_s=15.0)
    assert len(blocks) == 2
    assert blocks[0].telugu == "నువ్వంటే నాకు ప్రాణం"
    assert blocks[0].english == "You are my very breath"
    assert blocks[1].start_s == 4.5
    assert blocks[1].end_s == 8.0

    shifted = shift_lyric_timings(blocks, -1.0)
    assert shifted[1].start_s == 3.5
    assert shifted[1].end_s == 7.0
    assert shifted[0].start_s >= 0.0


def test_ass_generation_styles(tmp_path: Path) -> None:
    blocks = [
        LyricBlock(0, "నువ్వంటే నాకు ప్రాణం", "You are my very breath", 0.5, 4.0),
        LyricBlock(1, "మౌనం కూడా పాటైంది", "Even silence became a song", 4.2, 8.0),
    ]
    for style_name, expected_tag in (
        ("gold", "&H006BC7F5&"),
        ("pop", r"\fscx106\fscy106"),
        ("neon", "&H00FFF000&"),
        ("minimal", r"\fad("),
    ):
        ass_path = tmp_path / f"{style_name}.ass"
        generate_ass_file(blocks, ass_path, style=style_name)  # type: ignore[arg-type]
        content = ass_path.read_text(encoding="utf-8-sig")
        assert expected_tag in content
        assert "PlayResX: 1080" in content
        assert "PlayResY: 1920" in content
        stripped = re.sub(r"\{[^}]*\}", "", content)
        assert "నువ్వంటే నాకు ప్రాణం" in stripped


def test_telugu_ass_shaping_renders_non_blank_frame() -> None:
    ok, msg = check_telugu_ass_shaping()
    assert ok is True, f"Telugu ASS shaping check failed: {msg}"


def test_reel_with_burned_telugu_subtitles(tmp_path: Path) -> None:
    img = tmp_path / "bg.jpg"
    Image.new("RGB", (1920, 1080), (25, 30, 45)).save(img, format="JPEG")

    ass_path = tmp_path / "subs.ass"
    generate_ass_file(
        [LyricBlock(0, "నమస్తే తెలుగు", "Hello Telugu", 0.2, 3.5)],
        ass_path,
        style="Floating",
    )

    res = build_silent_reel(
        SilentReelConfig(
            media_path=img,
            quote="Quiet nights.",
            duration_s=4,
            ass_path=ass_path,
            output_dir=tmp_path / "out_sub",
            name_prefix="sub_test",
        )
    )
    info = probe_media(res.video_path)
    assert info.width == REEL_WIDTH
    assert info.height == REEL_HEIGHT
    assert abs(info.fps - REEL_FPS) < 0.2
    assert info.has_audio is False
    assert [p for p in TMP_ROOT.iterdir() if p.is_dir()] == [] if TMP_ROOT.exists() else True


def test_cli_dry_run_clip_and_silent(tmp_path: Path, capsys) -> None:
    img = tmp_path / "src.jpg"
    Image.new("RGB", (1080, 1920), (30, 30, 40)).save(img, format="JPEG")

    rc1 = cli_main([
        "silent",
        "--media",
        str(img),
        "--quote",
        "Stay in the dark until the frame breathes.",
        "--duration",
        "15",
        "--dry-run",
    ])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "DRY RUN SILENT" in out1
    assert "-an" in out1

    rc2 = cli_main([
        "clip",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "--dry-run",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "DRY RUN" in out2
    assert "-an" in out2


def test_slice_captions_and_famous_window_snap(tmp_path: Path) -> None:
    raw_caps = [
        LyricBlock(0, "♪ First line ♪", "", 96.8, 99.0),
        LyricBlock(1, "[in Hindi] ♪ Second line ♪", "", 99.2, 104.0),
        LyricBlock(2, "Third line", "", 104.1, 108.5),
    ]
    meta = YouTubeMetadata(
        url="https://youtube.com/watch?v=test",
        video_id="test",
        title="Test Song",
        channel="Meherr",
        duration_s=240.0,
        max_height=1080,
        heatmap=[
            {"start_time": 98.0, "end_time": 128.0, "value": 0.95},
        ],
    )
    win = find_famous_song_window(meta, duration_s=30.0, job_dir=tmp_path, raw_captions=raw_caps)
    # Raw heatmap starts near 98.0; snapping (±1.5s) picks 99.2 or 96.8
    assert win.start_s in (96.8, 99.2)

    sliced = slice_captions_for_window(raw_caps, 99.2, 129.2)
    assert len(sliced) == 2
    assert sliced[0].telugu == "Second line"
    assert sliced[0].start_s == 0.0
    assert sliced[0].end_s < sliced[1].start_s  # strict non-overlapping come-and-go cues

    dry = render_famous_continuous_reel(
        ContinuousClipConfig(
            url="https://youtube.com/watch?v=test",
            duration_s=30.0,
            lyrics_blocks=sliced,
            output_dir=tmp_path / "out",
            dry_run=True,
        )
    )
    assert dry.dry_run is True
    assert "ass=filename=subtitles.ass" in dry.filter_graph
    assert "trim=start=" in dry.filter_graph

    wrapped = _wrap_latin_lines("I'm such a good guy, yet what am I to you?")
    assert wrapped == ["I'm such a good guy,", "yet what am I to you?"]

