"""Pillow-based 2x supersampled typography and kinetic line PNG renderer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config.constants import (
    REEL_HEIGHT,
    REEL_WIDTH,
    SAFE_X_MAX,
    SAFE_X_MIN,
    SAFE_Y_MAX,
    SAFE_Y_MIN,
    SILENT_FINAL_HOLD_S,
    SILENT_LINE_HEIGHT,
    SILENT_LINE_REVEAL_S,
    SILENT_REVEAL_START_S,
    SILENT_TEXT_SIDE_MARGIN,
    WINDOWS_FONTS_DIR,
)
from core.ffmpeg_utils import resolve_font_path

logger = logging.getLogger("meherr_reel_studio.text_render")

TextStyleName = Literal["Serif Elegant", "Clean Sans"]
TextPositionName = Literal["upper", "center", "lower"]

_SERIF_FONT_ORDER = ("georgia.ttf", "georgiab.ttf", "times.ttf", "segoeui.ttf")
_SANS_FONT_ORDER = ("segoeui.ttf", "arial.ttf", "calibri.ttf")
_ITALIC_SERIF_ORDER = ("georgiai.ttf", "georgia.ttf", "segoeuii.ttf", "arial.ttf")
_ITALIC_SANS_ORDER = ("segoeuii.ttf", "segoeui.ttf", "ariali.ttf", "arial.ttf")


@dataclass(slots=True)
class KineticOverlayLayer:
    """One cropped transparent PNG layer with its target screen box and reveal time."""

    png_path: Path
    filename: str
    x: int
    y: int
    width: int
    height: int
    start_s: float
    fade_s: float
    slide_px: int
    is_scrim: bool = False


def _load_pil_font(font_path: Path | None, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=size_px)
        except OSError as exc:
            logger.warning("Could not load font %s: %s", font_path, exc)
    return ImageFont.load_default()


def _wrap_text_to_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: int,
    max_lines: int = 5,
) -> list[str]:
    """Word-wrap text respecting explicit newlines and capped at ``max_lines``."""
    paragraphs = [p.strip() for p in text.strip().splitlines() if p.strip()]
    if not paragraphs:
        return []

    lines: list[str] = []
    for para in paragraphs:
        words = para.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            bbox = draw.textbbox((0, 0), candidate, font=font)
            width = bbox[2] - bbox[0]
            if width <= max_width_px or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)

    if len(lines) > max_lines:
        # Merge overflow onto the last allowed line only when shrinking font didn't fit
        kept = lines[: max_lines - 1]
        tail = " ".join(lines[max_lines - 1 :])
        kept.append(tail)
        return kept
    return lines


def _fit_quote_lines(
    quote: str,
    font_path: Path | None,
    max_width_2x: int,
    max_height_2x: int,
    max_lines: int = 5,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int]:
    """Auto-fit quote font size at 2x resolution so it stays in 3-5 lines & safe box."""
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)

    paragraphs = [p.strip() for p in quote.strip().splitlines() if p.strip()]
    if not paragraphs:
        paragraphs = ["..."]

    for size_1x in range(56, 27, -2):
        size_2x = size_1x * 2
        font = _load_pil_font(font_path, size_2x)
        # Try strict wrapping without forced tail-merge
        wrapped: list[str] = []
        fits_lines = True
        for para in paragraphs:
            words = para.split()
            current = ""
            for word in words:
                candidate = f"{current} {word}".strip() if current else word
                bbox = draw.textbbox((0, 0), candidate, font=font)
                if (bbox[2] - bbox[0]) <= max_width_2x or not current:
                    current = candidate
                else:
                    wrapped.append(current)
                    current = word
            if current:
                wrapped.append(current)

        if len(wrapped) > max_lines:
            fits_lines = False

        # Check widest line doesn't exceed max_width_2x
        max_line_w = 0
        for line in wrapped:
            bbox = draw.textbbox((0, 0), line, font=font)
            max_line_w = max(max_line_w, bbox[2] - bbox[0])

        line_step = int(round(size_2x * SILENT_LINE_HEIGHT))
        total_h = len(wrapped) * line_step
        if fits_lines and max_line_w <= max_width_2x and total_h <= max_height_2x:
            return font, wrapped, size_2x

    fallback_size_2x = 28 * 2
    fallback_font = _load_pil_font(font_path, fallback_size_2x)
    return fallback_font, _wrap_text_to_lines(draw, quote, fallback_font, max_width_2x, max_lines), fallback_size_2x


def compute_line_reveal_schedule(
    num_quote_lines: int,
    has_author: bool,
    duration_s: float,
) -> list[float]:
    """Compute reveal timestamps starting at 0.4s with >=2.5s final hold."""
    total_items = num_quote_lines + (1 if has_author else 0)
    if total_items <= 0:
        return []

    start = SILENT_REVEAL_START_S
    latest_reveal_end = max(start + SILENT_LINE_REVEAL_S, duration_s - SILENT_FINAL_HOLD_S)
    available_span = max(0.2, latest_reveal_end - start - SILENT_LINE_REVEAL_S)

    if total_items == 1:
        return [start]

    ideal_gap = 0.55
    gap = min(ideal_gap, available_span / max(1, total_items - 1))
    times = [round(start + i * gap, 3) for i in range(num_quote_lines)]
    if has_author:
        # Author appears slightly after the last quote line
        author_t = round(min(latest_reveal_end - SILENT_LINE_REVEAL_S, times[-1] + max(gap, 0.35)), 3)
        times.append(max(times[-1] + 0.15, author_t))
    return times


def render_kinetic_text_layers(
    job_dir: Path,
    quote: str,
    author: str = "",
    style: TextStyleName = "Serif Elegant",
    position: TextPositionName = "center",
    duration_s: float = 15.0,
) -> list[KineticOverlayLayer]:
    """Render 2x supersampled scrim + per-line PNG overlays downscaled to 1x.

    Every layer stays strictly inside the Instagram safe zone with >=90px side
    margins, soft drop shadow (blur 12 @ 1x, 55% opacity), and subtle dark scrim.
    """
    scale = 2
    w_2x = REEL_WIDTH * scale
    h_2x = REEL_HEIGHT * scale

    # Safe zone with >= 90px side margin inside 1080x1920 -> x in [90, 960]
    left_bound_1x = max(SAFE_X_MIN, SILENT_TEXT_SIDE_MARGIN)  # 90
    right_bound_1x = min(SAFE_X_MAX, REEL_WIDTH - SILENT_TEXT_SIDE_MARGIN)  # 960
    safe_center_x_1x = (left_bound_1x + right_bound_1x) // 2  # 525
    max_text_width_1x = right_bound_1x - left_bound_1x  # 870
    max_text_width_2x = max_text_width_1x * scale

    safe_y_top_1x = SAFE_Y_MIN + 80  # leave room for optional hook at top
    safe_y_bot_1x = SAFE_Y_MAX - 60
    max_text_height_2x = int((safe_y_bot_1x - safe_y_top_1x) * 0.65) * scale

    font_order = _SERIF_FONT_ORDER if style == "Serif Elegant" else _SANS_FONT_ORDER
    author_order = _ITALIC_SERIF_ORDER if style == "Serif Elegant" else _ITALIC_SANS_ORDER
    main_font_path = resolve_font_path(font_order, WINDOWS_FONTS_DIR)
    author_font_path = resolve_font_path(author_order, WINDOWS_FONTS_DIR)

    quote_font, lines, size_2x = _fit_quote_lines(
        quote=quote,
        font_path=main_font_path,
        max_width_2x=max_text_width_2x,
        max_height_2x=max_text_height_2x,
        max_lines=5,
    )

    clean_author = author.strip()
    if clean_author and not clean_author.startswith(("—", "-", "~")):
        clean_author = f"— {clean_author}"
    author_size_2x = max(22 * scale, int(size_2x * 0.62))
    author_font = _load_pil_font(author_font_path, author_size_2x)

    line_step_2x = int(round(size_2x * SILENT_LINE_HEIGHT))
    author_gap_2x = int(round(size_2x * 0.65)) if clean_author else 0
    author_h_2x = int(round(author_size_2x * 1.3)) if clean_author else 0
    total_block_h_2x = len(lines) * line_step_2x + author_gap_2x + author_h_2x

    # Position vertically inside the safe zone
    if position == "upper":
        block_top_1x = safe_y_top_1x + 40
    elif position == "lower":
        block_top_1x = max(safe_y_top_1x, safe_y_bot_1x - (total_block_h_2x // scale) - 30)
    else:  # center
        mid_y_1x = (safe_y_top_1x + safe_y_bot_1x) // 2
        block_top_1x = max(safe_y_top_1x, mid_y_1x - (total_block_h_2x // (2 * scale)))

    block_top_2x = block_top_1x * scale
    center_x_2x = safe_center_x_1x * scale

    layers: list[KineticOverlayLayer] = []

    # 1. Subtle dark gradient scrim layer (full width across text vertical band)
    scrim_pad_y_1x = 90
    scrim_y0_1x = max(SAFE_Y_MIN, block_top_1x - scrim_pad_y_1x)
    scrim_y1_1x = min(SAFE_Y_MAX, block_top_1x + (total_block_h_2x // scale) + scrim_pad_y_1x)
    scrim_h_1x = max(40, scrim_y1_1x - scrim_y0_1x)

    scrim_img = Image.new("RGBA", (REEL_WIDTH, scrim_h_1x), (0, 0, 0, 0))
    scrim_draw = ImageDraw.Draw(scrim_img)
    for row in range(scrim_h_1x):
        norm = abs((row / max(1, scrim_h_1x - 1)) * 2.0 - 1.0)
        # Smooth bell-shaped dark scrim (~42% peak opacity at center, 0 at edges)
        alpha = int(round(108 * max(0.0, 1.0 - norm * norm)))
        scrim_draw.line([(0, row), (REEL_WIDTH, row)], fill=(6, 6, 10, alpha))

    scrim_name = "scrim.png"
    scrim_path = job_dir / scrim_name
    scrim_img.save(scrim_path, format="PNG")
    layers.append(
        KineticOverlayLayer(
            png_path=scrim_path,
            filename=scrim_name,
            x=0,
            y=scrim_y0_1x,
            width=REEL_WIDTH,
            height=scrim_h_1x,
            start_s=0.0,
            fade_s=0.25,
            slide_px=0,
            is_scrim=True,
        )
    )

    # 2. Render each line at 2x with soft drop shadow (blur 12 @ 1x -> 24 @ 2x, 55% alpha),
    #    then downscale 2x -> 1x with LANCZOS and crop tightly to bounding box.
    reveal_times = compute_line_reveal_schedule(len(lines), bool(clean_author), duration_s)
    shadow_pad_2x = 72
    shadow_blur_2x = 24
    shadow_alpha = int(round(255 * 0.55))

    def _render_single_line_layer(
        idx: int,
        text_str: str,
        font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        y_2x: int,
        fill_rgba: tuple[int, int, int, int],
        start_s: float,
    ) -> KineticOverlayLayer:
        probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        bbox = probe.textbbox((0, 0), text_str, font=font_obj)
        tw = max(4, bbox[2] - bbox[0])
        th = max(4, bbox[3] - bbox[1])

        # Ensure even 1x dimensions after 2x -> 1x downscale
        canvas_w_2x = ((tw + shadow_pad_2x * 2 + 3) // 4) * 4
        canvas_h_2x = ((th + shadow_pad_2x * 2 + 3) // 4) * 4

        shadow_canvas = Image.new("RGBA", (canvas_w_2x, canvas_h_2x), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(shadow_canvas)
        draw_x = (canvas_w_2x - tw) // 2 - bbox[0]
        draw_y = (canvas_h_2x - th) // 2 - bbox[1]
        s_draw.text((draw_x, draw_y + 8), text_str, font=font_obj, fill=(0, 0, 0, shadow_alpha))
        shadow_canvas = shadow_canvas.filter(ImageFilter.GaussianBlur(radius=shadow_blur_2x))

        fg_canvas = Image.new("RGBA", (canvas_w_2x, canvas_h_2x), (0, 0, 0, 0))
        fg_draw = ImageDraw.Draw(fg_canvas)
        fg_draw.text((draw_x, draw_y), text_str, font=font_obj, fill=fill_rgba)

        combined_2x = Image.alpha_composite(shadow_canvas, fg_canvas)
        w_1x = canvas_w_2x // scale
        h_1x = canvas_h_2x // scale
        downscaled = combined_2x.resize((w_1x, h_1x), Image.Resampling.LANCZOS)

        x_1x = max(0, min(REEL_WIDTH - w_1x, (center_x_2x // scale) - (w_1x // 2)))
        y_1x = max(0, min(REEL_HEIGHT - h_1x, (y_2x - shadow_pad_2x) // scale))

        fname = f"text_line_{idx}.png"
        fpath = job_dir / fname
        downscaled.save(fpath, format="PNG")
        return KineticOverlayLayer(
            png_path=fpath,
            filename=fname,
            x=x_1x,
            y=y_1x,
            width=w_1x,
            height=h_1x,
            start_s=start_s,
            fade_s=SILENT_LINE_REVEAL_S,
            slide_px=18,
            is_scrim=False,
        )

    for i, line_txt in enumerate(lines):
        line_y_2x = block_top_2x + i * line_step_2x
        layers.append(
            _render_single_line_layer(
                idx=i,
                text_str=line_txt,
                font_obj=quote_font,
                y_2x=line_y_2x,
                fill_rgba=(245, 242, 236, 255),
                start_s=reveal_times[i],
            )
        )

    if clean_author:
        author_y_2x = block_top_2x + len(lines) * line_step_2x + author_gap_2x
        layers.append(
            _render_single_line_layer(
                idx=len(lines),
                text_str=clean_author,
                font_obj=author_font,
                y_2x=author_y_2x,
                fill_rgba=(212, 198, 176, 235),
                start_s=reveal_times[-1],
            )
        )

    return layers
