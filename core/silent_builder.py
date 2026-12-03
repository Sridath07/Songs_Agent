"""Silent Reel Builder: photo/video + kinetic quote typography + Signature Filter."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

from config.constants import (
    REEL_FPS,
    REEL_HEIGHT,
    REEL_WIDTH,
    SILENT_OUTPUT_DIR,
)
from core.captions import generate_silent_caption_text, record_history_entry
from core.ffmpeg_utils import (
    build_filter_graph,
    extract_cover_frame,
    format_command_for_display,
    get_video_encoder_args,
    job_temp_dir,
    load_filter_preset,
    probe_media,
    run_ffmpeg,
    sanitize_filename,
)
from core.text_render import (
    TextPositionName,
    TextStyleName,
    render_kinetic_text_layers,
)

logger = logging.getLogger("meherr_reel_studio.silent_builder")

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})


@dataclass(slots=True)
class SilentReelConfig:
    """Configuration for building a Silent Reel."""

    media_path: Path
    quote: str
    author: str = ""
    hook_text: str = ""
    song_name: str = ""
    song_notes: str = ""
    suggested_start_s: float = 0.0
    duration_s: int = 15
    text_style: TextStyleName = "Serif Elegant"
    position: TextPositionName = "center"
    pan_drift: bool = True
    save_reference: bool = False
    ass_path: Path | None = None
    output_dir: Path = SILENT_OUTPUT_DIR
    name_prefix: str = ""
    dry_run: bool = False


@dataclass(slots=True)
class SilentReelResult:
    """Result artifacts from Silent Reel Builder."""

    video_path: Path
    cover_path: Path
    caption_path: Path
    reference_path: Path | None = None
    ffmpeg_command: str = ""
    filter_graph: str = ""
    dry_run: bool = False


def prepare_2x_portrait_image(
    src_image: Path,
    dest_png: Path,
    target_width: int = REEL_WIDTH,
    target_height: int = REEL_HEIGHT,
) -> Path:
    """Smart-center crop an image to target ratio and upscale 2x for zoompan."""
    target_w = int(target_width) * 2
    target_h = int(target_height) * 2
    target_ratio = target_w / max(1, target_h)

    with Image.open(src_image) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        src_w, src_h = img.size
        src_ratio = src_w / max(1, src_h)

        if src_ratio > target_ratio:
            # Wider than 9:16 -> crop horizontally around center
            new_w = max(2, int(round(src_h * target_ratio)))
            left = max(0, (src_w - new_w) // 2)
            cropped = img.crop((left, 0, left + new_w, src_h))
        else:
            # Taller than 9:16 -> crop vertically around upper-center (bias slightly up for subjects)
            new_h = max(2, int(round(src_w / target_ratio)))
            top = max(0, int((src_h - new_h) * 0.4))
            cropped = img.crop((0, top, src_w, top + new_h))

        upscaled = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
        upscaled.save(dest_png, format="PNG")
    return dest_png


def build_silent_reel(
    config: SilentReelConfig,
    preset: dict[str, Any] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> SilentReelResult:
    """Build a muted 1080x1920 30fps Silent Reel with kinetic typography and cover."""
    src_path = Path(config.media_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input media not found: {src_path}")

    active_preset = dict(preset) if preset is not None else load_filter_preset()
    # Silent reels default loop_crossfade to ON unless explicitly disabled in preset/UI
    if "loop_crossfade" not in active_preset or preset is None:
        active_preset["loop_crossfade"] = True

    duration_s = float(max(5, int(config.duration_s)))
    frames = int(round(duration_s * REEL_FPS))
    ext = src_path.suffix.lower()
    is_image = ext in IMAGE_EXTENSIONS
    if not is_image and ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported media format {ext!r}. Use JPG/PNG/WEBP or MP4/MOV/MKV.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = sanitize_filename(config.name_prefix or stamp)
    if not stem.endswith("_silent"):
        stem = sanitize_filename(f"{stem}_silent")

    out_dir = Path(config.output_dir)
    if not config.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    video_out = out_dir / f"{stem}.mp4"
    cover_out = out_dir / f"{stem}_cover.jpg"
    caption_out = out_dir / f"{stem}_caption.txt"
    ref_out: Path | None = None

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0.0, min(1.0, frac)), msg)

    _report(0.05, "Preparing 2x canvas and kinetic typography...")

    with job_temp_dir("silent") as job_dir:
        src_has_audio = False
        if is_image:
            local_src = "bg_2x.png"
            prepare_2x_portrait_image(src_path, job_dir / local_src)
            if config.pan_drift:
                pan_expr = f"iw/2-(iw/zoom/2)+(iw*0.012*(1-cos(PI*on/{frames}))/2)"
            else:
                pan_expr = "iw/2-(iw/zoom/2)"
            pre_filter = (
                f"zoompan=z='min(zoom+0.0006,1.12)':"
                f"x='{pan_expr}':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={REEL_WIDTH}x{REEL_HEIGHT}:fps={REEL_FPS}"
            )
            src_w, src_h = REEL_WIDTH, REEL_HEIGHT
            src_duration = duration_s
        else:
            info = probe_media(src_path)
            src_has_audio = info.has_audio
            local_src = f"src_video{ext}"
            shutil.copy2(src_path, job_dir / local_src)
            pre_filter = f"trim=duration={duration_s:.3f},setpts=PTS-STARTPTS"
            src_w = info.width or REEL_WIDTH
            src_h = info.height or REEL_HEIGHT
            src_duration = info.duration or duration_s

        kinetic_layers = render_kinetic_text_layers(
            job_dir=job_dir,
            quote=config.quote,
            author=config.author,
            style=config.text_style,
            position=config.position,
            duration_s=duration_s,
        )

        ass_rel: str | None = None
        if config.ass_path and Path(config.ass_path).is_file():
            ass_rel = "subtitles.ass"
            shutil.copy2(config.ass_path, job_dir / ass_rel)

        fg_options: dict[str, Any] = {
            "job_dir": job_dir,
            "src_width": src_w,
            "src_height": src_h,
            "duration_s": duration_s,
            "pre_filter": pre_filter,
            "kinetic_layers": kinetic_layers,
            "hook_text": config.hook_text,
            "ass_filename": ass_rel,
            "loop_crossfade": bool(active_preset.get("loop_crossfade", True)),
        }
        spec = build_filter_graph(active_preset, mode="silent", options=fg_options)

        cmd: list[str] = ["ffmpeg", "-hide_banner", "-y"]
        if not is_image:
            if src_duration < duration_s:
                cmd.extend(["-stream_loop", "-1"])
            cmd.extend(["-t", f"{duration_s:.3f}"])
        cmd.extend(["-i", local_src])

        for extra in spec.extra_inputs:
            cmd.extend(extra)

        out_rel = "silent_out.mp4"
        encoder_args = get_video_encoder_args()
        cmd.extend([
            "-filter_complex",
            spec.filter_complex,
            "-map",
            spec.output_label,
            "-an",  # ALWAYS muted by default
            *encoder_args,
            "-t",
            f"{duration_s:.3f}",
            out_rel,
        ])

        cmd_display = format_command_for_display(cmd)
        if config.dry_run:
            run_ffmpeg(cmd, cwd=job_dir, total_duration_s=duration_s, dry_run=True)
            return SilentReelResult(
                video_path=video_out,
                cover_path=cover_out,
                caption_path=caption_out,
                ffmpeg_command=cmd_display,
                filter_graph=spec.filter_complex,
                dry_run=True,
            )

        _report(0.15, "Rendering Silent Reel...")
        run_ffmpeg(
            cmd,
            cwd=job_dir,
            total_duration_s=duration_s,
            progress_cb=lambda f, m: _report(0.15 + f * 0.72, m),
        )
        shutil.copy2(job_dir / out_rel, video_out)

        # Optional local-only reference file with original audio for sync check
        if config.save_reference and not is_image and src_has_audio:
            ref_out = out_dir / f"{stem}_REFERENCE_DO_NOT_UPLOAD.mp4"
            ref_cmd = [
                "ffmpeg",
                "-hide_banner",
                "-y",
                "-i",
                out_rel,
            ]
            if src_duration < duration_s:
                ref_cmd.extend(["-stream_loop", "-1"])
            ref_cmd.extend([
                "-t",
                f"{duration_s:.3f}",
                "-i",
                local_src,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                "ref_out.mp4",
            ])
            run_ffmpeg(ref_cmd, cwd=job_dir)
            shutil.copy2(job_dir / "ref_out.mp4", ref_out)

    _report(0.90, "Extracting cover frame and generating captions...")
    cover_t = max(1.0, duration_s - 2.0)
    extract_cover_frame(video_out, cover_out, timestamp_s=cover_t)

    caption_txt = generate_silent_caption_text(
        quote=config.quote,
        author=config.author,
        song_name=config.song_name,
        song_notes=config.song_notes,
        suggested_start_s=config.suggested_start_s,
    )
    caption_out.write_text(caption_txt, encoding="utf-8")

    record_history_entry(
        {
            "kind": "silent",
            "title": config.quote.splitlines()[0][:60] if config.quote.strip() else stem,
            "video_path": str(video_out),
            "cover_path": str(cover_out),
            "caption_path": str(caption_out),
            "duration_s": duration_s,
            "look": active_preset.get("active_look", "Meherr Dark (Default)"),
        }
    )

    _report(1.0, "Silent Reel ready!")
    return SilentReelResult(
        video_path=video_out,
        cover_path=cover_out,
        caption_path=caption_out,
        reference_path=ref_out,
        ffmpeg_command=cmd_display,
        filter_graph=spec.filter_complex,
        dry_run=False,
    )
