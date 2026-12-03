"""Phase 1 tests: filename sanitizing, timestamps, filter graph, and Silent Reel Builder."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from config.constants import (
    DEFAULT_TRADEMARK_PRESET,
    MAX_FILENAME_LENGTH,
    REEL_FPS,
    REEL_HEIGHT,
    REEL_WIDTH,
    SAFE_X_MAX,
    SAFE_X_MIN,
    SAFE_Y_MAX,
    SAFE_Y_MIN,
    TMP_ROOT,
)
from core.captions import generate_silent_caption_text
from core.ffmpeg_utils import (
    apply_look_variant,
    build_filter_graph,
    job_temp_dir,
    load_filter_preset,
    parse_timestamp,
    probe_media,
    render_single_frame_preview,
    sanitize_filename,
)
from core.silent_builder import SilentReelConfig, build_silent_reel
from core.text_render import render_kinetic_text_layers


def test_sanitize_filename_windows_illegal_and_utf8() -> None:
    raw = '  తెలుగు: Song<>Name/With\\Illegal|Chars?*And"Quotes"   '
    sanitized = sanitize_filename(raw)
    for ch in '<>:"/\\|?*':
        assert ch not in sanitized
    assert "తెలుగు" in sanitized
    assert len(sanitized) <= MAX_FILENAME_LENGTH

    long_name = "a" * 120
    assert len(sanitize_filename(long_name)) == MAX_FILENAME_LENGTH
    assert sanitize_filename("CON") != "CON"
    assert sanitize_filename("   ...") == "reel"


def test_parse_timestamp_formats() -> None:
    assert parse_timestamp(None) is None
    assert parse_timestamp("") is None
    assert parse_timestamp("74.5") == 74.5
    assert parse_timestamp("01:14") == 74.0
    assert parse_timestamp("01:02:03") == 3723.0


def test_filter_preset_and_look_variants() -> None:
    preset = load_filter_preset()
    assert preset["backdrop"] == "blur"
    assert preset["grain"] == 16
    assert "Noir" in preset["looks"]
    assert "Warm Ember" in preset["looks"]
    assert "Cold Teal" in preset["looks"]

    noir = apply_look_variant(preset, "Noir")
    assert noir["active_look"] == "Noir"
    assert noir["saturation"] == 0.15


def test_build_filter_graph_order_and_modes() -> None:
    preset = dict(DEFAULT_TRADEMARK_PRESET)
    preset["hook_text"] = "One two three four five six seven eight"
    spec_blur = build_filter_graph(preset, mode="youtube", options={"duration_s": 15.0})
    fg = spec_blur.filter_complex
    # Grain appears after eq/vignette and before hook/watermark
    idx_grade = fg.find("colorbalance=")
    idx_vignette = fg.find("vignette=")
    idx_grain = fg.find("noise=alls=16:allf=t+u")
    idx_hook = fg.find("One two three four five six")
    idx_wm = fg.find("@meherr.verse")
    assert 0 < idx_grade < idx_vignette < idx_grain < idx_hook < idx_wm
    assert "seven" not in fg  # capped at 6 words

    preset_solid = dict(preset)
    preset_solid["backdrop"] = "solid"
    spec_solid = build_filter_graph(preset_solid, mode="youtube")
    assert "pad=1080:1920" in spec_solid.filter_complex
    assert "#08080a" in spec_solid.filter_complex


def test_temp_dir_cleaned_on_exception() -> None:
    created_path: Path | None = None
    try:
        with job_temp_dir("failtest") as jdir:
            created_path = jdir
            (jdir / "temp.txt").write_text("x", encoding="utf-8")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert created_path is not None
    assert not created_path.exists()
    assert created_path.parent == TMP_ROOT


def test_kinetic_text_layers_within_safe_zone(tmp_path: Path) -> None:
    layers = render_kinetic_text_layers(
        job_dir=tmp_path,
        quote="In the quiet hours, even silence learns to echo softly.",
        author="Meherr",
        style="Serif Elegant",
        position="center",
        duration_s=15.0,
    )
    assert len(layers) >= 3  # scrim + >=1 quote line + author
    text_layers = [l for l in layers if not l.is_scrim]
    for l in text_layers:
        assert l.png_path.is_file()
        assert l.x >= 0
        assert l.x + l.width <= REEL_WIDTH
        assert l.y >= SAFE_Y_MIN - 40
        assert l.y + l.height <= SAFE_Y_MAX + 40
    # Monotonic reveal and >=2.5s final hold
    starts = [l.start_s for l in text_layers]
    assert starts == sorted(starts)
    assert starts[-1] <= 15.0 - 2.5


def test_silent_caption_generation() -> None:
    txt = generate_silent_caption_text(
        quote="Stillness is loud.",
        author="Meherr",
        song_name="Nuvvunte Chaley",
        suggested_start_s=74,
    )
    assert "CAPTION VARIANT 1" in txt
    assert "CAPTION VARIANT 2" in txt
    assert "CAPTION VARIANT 3" in txt
    assert "Nuvvunte Chaley" in txt
    assert "~01:14" in txt


def test_silent_reel_end_to_end_and_preview(tmp_path: Path) -> None:
    src_img = tmp_path / "photo.jpg"
    Image.new("RGB", (1920, 1080), (40, 50, 70)).save(src_img, format="JPEG")

    # Fast single-frame look preview
    prev_jpg = tmp_path / "look_preview.jpg"
    render_single_frame_preview(
        src_img,
        prev_jpg,
        load_filter_preset(),
        mode="youtube",
        hook_text="Wait for the quiet",
    )
    assert prev_jpg.is_file()
    with Image.open(prev_jpg) as im:
        assert im.size == (REEL_WIDTH, REEL_HEIGHT)

    # Dry-run test
    dry_res = build_silent_reel(
        SilentReelConfig(
            media_path=src_img,
            quote="Some nights only the rain understands.",
            author="Meherr",
            hook_text="Read this twice",
            song_name="Midnight Rain",
            suggested_start_s=45.0,
            duration_s=5,
            output_dir=tmp_path / "out_dry",
            name_prefix="dry_test",
            dry_run=True,
        )
    )
    assert dry_res.dry_run is True
    assert not (tmp_path / "out_dry").exists()
    assert "zoompan=" in dry_res.filter_graph
    assert "-an" in dry_res.ffmpeg_command

    # Real 5s Silent Reel render verifying 1080x1920, 30fps, muted (-an), clean .tmp
    res = build_silent_reel(
        SilentReelConfig(
            media_path=src_img,
            quote="Some nights only the rain understands.",
            author="Meherr",
            hook_text="Read this twice",
            song_name="Midnight Rain",
            suggested_start_s=45.0,
            duration_s=5,
            output_dir=tmp_path / "out_real",
            name_prefix="phase1_check",
            dry_run=False,
        )
    )
    assert res.video_path.is_file()
    assert res.cover_path.is_file()
    assert res.caption_path.is_file()

    info = probe_media(res.video_path)
    assert info.width == REEL_WIDTH
    assert info.height == REEL_HEIGHT
    assert abs(info.fps - REEL_FPS) < 0.2
    assert info.has_audio is False

    # Confirm .tmp has no leftover job directories
    leftovers = [p for p in TMP_ROOT.iterdir() if p.is_dir()] if TMP_ROOT.exists() else []
    assert leftovers == []
