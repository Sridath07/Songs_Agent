"""Centralized constants, paths, and safe-zone definitions for meherr-reel-studio."""

from __future__ import annotations

from pathlib import Path
from typing import Final

# Project paths
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
CONFIG_DIR: Final[Path] = PROJECT_ROOT / "config"
TMP_ROOT: Final[Path] = PROJECT_ROOT / ".tmp"
OUTPUT_ROOT: Final[Path] = PROJECT_ROOT / "output"
READY_TO_POST_ROOT: Final[Path] = PROJECT_ROOT / "ready_to_post"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"
ASSETS_FONTS_DIR: Final[Path] = PROJECT_ROOT / "assets" / "fonts"
LYRICS_CACHE_DIR: Final[Path] = PROJECT_ROOT / "lyrics_cache"
FIXSUBS_CACHE_DIR: Final[Path] = OUTPUT_ROOT / ".fixsubs_cache"
SUBTITLE_SELFTEST_PNG: Final[Path] = LOGS_DIR / "subtitle_selftest.png"
YOUTUBE_OUTPUT_DIR: Final[Path] = OUTPUT_ROOT / "youtube_clips"
SILENT_OUTPUT_DIR: Final[Path] = OUTPUT_ROOT / "silent_reels"
HISTORY_PATH: Final[Path] = OUTPUT_ROOT / "history.json"
FILTER_PRESET_PATH: Final[Path] = CONFIG_DIR / "filter_preset.json"
SERVER_CONFIG_PATH: Final[Path] = CONFIG_DIR / "server.json"
SERVER_EXAMPLE_CONFIG_PATH: Final[Path] = CONFIG_DIR / "server.example.json"
BOT_LOCK_PATH: Final[Path] = TMP_ROOT / "bot.lock"
BOT_JOBS_PATH: Final[Path] = TMP_ROOT / "jobs.json"

# Output video specification (Instagram Reels 9:16 + Feed Post 4:5 + Square 1:1)
REEL_WIDTH: Final[int] = 1080
REEL_HEIGHT: Final[int] = 1920
REEL_FPS: Final[int] = 30
REEL_GOP: Final[int] = 60

FORMAT_MODES: Final[dict[str, dict[str, int | str]]] = {
    "reel": {
        "width": 1080,
        "height": 1920,
        "safe_y_min": 250,
        "safe_y_max": 1500,
        "hook_y": 320,
        "watermark_y_full": 1444,
        "center_x": 510,
        "label": "Reel 9:16",
    },
    "post": {
        "width": 1080,
        "height": 1350,
        "safe_y_min": 80,
        "safe_y_max": 1270,
        "hook_y": 120,
        "watermark_y_full": 1220,
        "center_x": 540,
        "label": "Post 4:5",
    },
    "square": {
        "width": 1080,
        "height": 1080,
        "safe_y_min": 60,
        "safe_y_max": 1020,
        "hook_y": 96,
        "watermark_y_full": 970,
        "center_x": 540,
        "label": "Square 1:1",
    },
}


def get_format_spec(mode: str | None) -> dict[str, int | str]:
    """Return normalized format dimensions and safe-zone coordinates for ``reel|post|square``."""
    key = str(mode or "reel").strip().lower()
    if key in ("9:16", "reels", "vertical"):
        key = "reel"
    elif key in ("4:5", "posts", "feed"):
        key = "post"
    elif key in ("1:1", "sq"):
        key = "square"
    return dict(FORMAT_MODES.get(key, FORMAT_MODES["reel"]))
MIN_SOURCE_HEIGHT: Final[int] = 1080
MIN_USABLE_HEIGHT: Final[int] = 480
VIDEO_FADE_IN_S: Final[float] = 0.15
VIDEO_FADE_OUT_S: Final[float] = 0.30
DEFAULT_MAX_VIDEO_DURATION_S: Final[float] = 3.0 * 3600.0
TELEGRAM_TARGET_MB_DEFAULT: Final[float] = 45.0
MIN_FREE_DISK_GB: Final[float] = 3.0

# Instagram safe zone (avoid top 250px, bottom ~420px, right ~120px)
SAFE_X_MIN: Final[int] = 60
SAFE_X_MAX: Final[int] = 960
SAFE_Y_MIN: Final[int] = 250
SAFE_Y_MAX: Final[int] = 1500
SAFE_WIDTH: Final[int] = SAFE_X_MAX - SAFE_X_MIN  # 900 px
SAFE_HEIGHT: Final[int] = SAFE_Y_MAX - SAFE_Y_MIN  # 1250 px
SAFE_CENTER_X: Final[int] = (SAFE_X_MIN + SAFE_X_MAX) // 2  # 510 px

# Signature filter & overlay defaults
SOLID_BG_COLOR: Final[str] = "#08080a"
BLUR_SIGMA: Final[int] = 35
BLUR_BRIGHTNESS: Final[float] = -0.35
BLUR_SATURATION: Final[float] = 0.80
CORNER_RADIUS_PX: Final[int] = 28
FEATHER_PX: Final[int] = 12
GRAIN_MIN: Final[int] = 6
GRAIN_MAX: Final[int] = 24
GRAIN_DEFAULT: Final[int] = 16
VIGNETTE_EXPR: Final[str] = "PI/5"
UNSHARP_DEFAULT: Final[float] = 0.4

# Hook & Watermark layout inside the safe zone
HOOK_MAX_WORDS: Final[int] = 6
HOOK_DURATION_S: Final[float] = 1.8
HOOK_FADE_IN_S: Final[float] = 0.15
HOOK_FADE_OUT_S: Final[float] = 0.25
HOOK_Y_DEFAULT: Final[int] = SAFE_Y_MIN + 70  # 320 px (upper third of safe zone)

WATERMARK_TEXT_DEFAULT: Final[str] = "@meherr.verse"
WATERMARK_ALPHA_DEFAULT: Final[float] = 0.35
# Centered 16:9 on 1080w spans y=656..1264; place watermark cleanly below video & above subtitle zone
WATERMARK_Y_16_9_BELOW: Final[int] = 1295
WATERMARK_Y_FULLFRAME: Final[int] = SAFE_Y_MAX - 56  # 1444 px (still above bottom 420px)

LOOP_CROSSFADE_S: Final[float] = 0.5

# Fonts (Windows Fonts directory)
WINDOWS_FONTS_DIR: Final[Path] = Path("C:/Windows/Fonts")
WATERMARK_FONT_ORDER: Final[tuple[str, ...]] = (
    "georgia.ttf",
    "segoeui.ttf",
    "arial.ttf",
)
TELUGU_FONT_ORDER: Final[tuple[str, ...]] = (
    "Nirmala.ttc",
    "gautami.ttf",
    "NotoSansTelugu-Regular.ttf",
)
ENGLISH_FONT_ORDER: Final[tuple[str, ...]] = (
    "segoeui.ttf",
    "georgia.ttf",
    "arial.ttf",
)

# Filename sanitization & history
MAX_FILENAME_LENGTH: Final[int] = 80
HISTORY_MAX_ITEMS: Final[int] = 10

# Silent Reel Builder defaults
SILENT_DURATIONS: Final[tuple[int, ...]] = (15, 20, 30)
SILENT_TEXT_SIDE_MARGIN: Final[int] = 90
SILENT_LINE_HEIGHT: Final[float] = 1.35
SILENT_REVEAL_START_S: Final[float] = 0.4
SILENT_LINE_REVEAL_S: Final[float] = 0.35
SILENT_FINAL_HOLD_S: Final[float] = 2.5

# Subtitle defaults
SUBTITLE_SYNC_MIN_S: Final[float] = -3.0
SUBTITLE_SYNC_MAX_S: Final[float] = 3.0
SUBTITLE_SYNC_STEP_S: Final[float] = 0.05
SUBTITLE_STYLES: Final[tuple[str, ...]] = ("gold", "pop", "neon", "minimal")
SUBTITLE_STYLE_DEFAULT: Final[str] = "gold"
SUBTITLE_POS_DEFAULT: Final[str] = "below"
SUBTITLE_MIN_CONFIDENCE_DEFAULT: Final[int] = 60

# Default trademark preset dictionary (source of truth for reset)
DEFAULT_TRADEMARK_PRESET: Final[dict] = {
    "active_look": "Meherr Dark (Default)",
    "backdrop": "blur",
    "solid_bg_color": SOLID_BG_COLOR,
    "blur_sigma": BLUR_SIGMA,
    "blur_brightness": BLUR_BRIGHTNESS,
    "blur_saturation": BLUR_SATURATION,
    "rounded_corners": True,
    "corner_radius": CORNER_RADIUS_PX,
    "feather_px": FEATHER_PX,
    "smart_crop": False,
    "brightness": -0.06,
    "contrast": 1.08,
    "saturation": 0.90,
    "colorbalance_bs": 0.03,
    "colorbalance_gs": -0.01,
    "colorbalance_rs": -0.02,
    "lut_path": "",
    "vignette_enabled": True,
    "vignette_angle": VIGNETTE_EXPR,
    "unsharp_amount": UNSHARP_DEFAULT,
    "grain": GRAIN_DEFAULT,
    "hook_enabled": True,
    "hook_text": "",
    "watermark_enabled": True,
    "watermark_text": WATERMARK_TEXT_DEFAULT,
    "watermark_alpha": WATERMARK_ALPHA_DEFAULT,
    "loop_crossfade": False,
    "looks": {
        "Meherr Dark (Default)": {
            "brightness": -0.06,
            "contrast": 1.08,
            "saturation": 0.90,
            "colorbalance_bs": 0.03,
            "colorbalance_gs": -0.01,
            "colorbalance_rs": -0.02,
            "grain": 16,
        },
        "Noir": {
            "brightness": -0.10,
            "contrast": 1.22,
            "saturation": 0.15,
            "colorbalance_bs": 0.02,
            "colorbalance_gs": 0.00,
            "colorbalance_rs": -0.02,
            "grain": 20,
        },
        "Warm Ember": {
            "brightness": -0.05,
            "contrast": 1.10,
            "saturation": 0.95,
            "colorbalance_bs": -0.03,
            "colorbalance_gs": 0.01,
            "colorbalance_rs": 0.05,
            "grain": 15,
        },
        "Cold Teal": {
            "brightness": -0.07,
            "contrast": 1.12,
            "saturation": 0.85,
            "colorbalance_bs": 0.06,
            "colorbalance_gs": -0.02,
            "colorbalance_rs": -0.05,
            "grain": 14,
        },
    },
}
