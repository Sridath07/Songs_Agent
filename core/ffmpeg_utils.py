"""FFmpeg utilities, Signature Filter graph builder, and process runner."""

from __future__ import annotations

import copy
import functools
import json
import logging
import re
import shutil
import subprocess
import threading
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from PIL import Image, ImageDraw, ImageFilter

from config.constants import (
    BLUR_BRIGHTNESS,
    BLUR_SATURATION,
    BLUR_SIGMA,
    CORNER_RADIUS_PX,
    DEFAULT_TRADEMARK_PRESET,
    FEATHER_PX,
    FILTER_PRESET_PATH,
    GRAIN_DEFAULT,
    GRAIN_MAX,
    GRAIN_MIN,
    HOOK_DURATION_S,
    HOOK_FADE_IN_S,
    HOOK_FADE_OUT_S,
    HOOK_MAX_WORDS,
    HOOK_Y_DEFAULT,
    LOOP_CROSSFADE_S,
    MAX_FILENAME_LENGTH,
    REEL_FPS,
    REEL_GOP,
    REEL_HEIGHT,
    REEL_WIDTH,
    SAFE_CENTER_X,
    SAFE_Y_MIN,
    SOLID_BG_COLOR,
    TMP_ROOT,
    UNSHARP_DEFAULT,
    VIGNETTE_EXPR,
    WATERMARK_ALPHA_DEFAULT,
    WATERMARK_FONT_ORDER,
    WATERMARK_TEXT_DEFAULT,
    WATERMARK_Y_16_9_BELOW,
    WATERMARK_Y_FULLFRAME,
    WINDOWS_FONTS_DIR,
    get_format_spec,
)

logger = logging.getLogger("meherr_reel_studio.ffmpeg")

_ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


class FFmpegError(RuntimeError):
    """Raised when FFmpeg or FFprobe fails."""

    def __init__(self, message: str, returncode: int = -1, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class JobCancelledError(RuntimeError):
    """Raised when a running job is cancelled cooperatively via cancel_event."""


_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()


def cancel_active_subprocesses() -> int:
    """Terminate all currently running FFmpeg subprocesses registered in this process."""
    killed = 0
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        try:
            if proc.poll() is None:
                proc.kill()
                killed += 1
        except OSError:
            pass
    return killed


@dataclass(slots=True)
class MediaInfo:
    """Probed media stream summary."""

    path: Path
    width: int
    height: int
    duration: float
    fps: float
    has_audio: bool
    codec_name: str = ""


@dataclass(slots=True)
class FFmpegResult:
    """Result from running or dry-running FFmpeg."""

    returncode: int
    command: list[str]
    stderr: str = ""
    dry_run: bool = False


@dataclass(slots=True)
class FilterGraphSpec:
    """Structured output of build_filter_graph."""

    filter_complex: str
    output_label: str
    extra_inputs: list[list[str]] = field(default_factory=list)
    staged_notes: list[str] = field(default_factory=list)
    fg_width: int = REEL_WIDTH
    fg_height: int = REEL_HEIGHT
    nosubs_label: str = ""


ProgressCallback = Callable[[float, str], None]


def sanitize_filename(name: str, max_length: int = MAX_FILENAME_LENGTH) -> str:
    """Sanitize a string into a UTF-8 safe Windows filename stem.

    Replaces Windows-illegal characters ``<>:"/\\|?*`` and control bytes,
    avoids reserved device names, strips trailing dots/spaces, and caps at
    ``max_length`` characters.
    """
    cleaned = unicodedata.normalize("NFC", str(name or ""))
    cleaned = _ILLEGAL_WIN_CHARS_RE.sub("_", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" .")
    cleaned = cleaned.replace(" ", "_")
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_.")

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("_.")

    if not cleaned or cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"reel_{cleaned}" if cleaned else "reel"
        cleaned = cleaned[:max_length]

    return cleaned


def parse_timestamp(value: str | float | int | None) -> float | None:
    """Parse ``MM:SS``, ``HH:MM:SS``, or numeric seconds into float seconds.

    Returns ``None`` if ``value`` is ``None`` or blank. Raises ``ValueError``
    on malformed or negative values.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        secs = float(value)
        if secs < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value}")
        return secs

    raw = str(value).strip()
    if not raw:
        return None

    parts = raw.split(":")
    if len(parts) == 1:
        secs = float(parts[0])
    elif len(parts) == 2:
        minutes = int(parts[0])
        seconds = float(parts[1])
        if minutes < 0 or seconds < 0 or seconds >= 60:
            raise ValueError(f"Invalid MM:SS timestamp: {raw!r}")
        secs = minutes * 60 + seconds
    elif len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        if hours < 0 or minutes < 0 or minutes >= 60 or seconds < 0 or seconds >= 60:
            raise ValueError(f"Invalid HH:MM:SS timestamp: {raw!r}")
        secs = hours * 3600 + minutes * 60 + seconds
    else:
        raise ValueError(f"Unsupported timestamp format: {raw!r}")

    if secs < 0:
        raise ValueError(f"Timestamp must be non-negative: {raw!r}")
    return secs


def format_timestamp(seconds: float, include_ms: bool = False) -> str:
    """Format seconds as ``MM:SS`` (or ``HH:MM:SS`` / ``MM:SS.d``)."""
    total = max(0.0, float(seconds))
    hours = int(total // 3600)
    rem = total - hours * 3600
    minutes = int(rem // 60)
    secs = rem - minutes * 60
    if include_ms:
        sec_str = f"{secs:05.2f}"
    else:
        sec_int = int(round(secs))
        if sec_int == 60:
            minutes += 1
            sec_int = 0
        if minutes == 60:
            hours += 1
            minutes = 0
        sec_str = f"{sec_int:02d}"
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{sec_str}"
    return f"{minutes:02d}:{sec_str}"


@contextmanager
def job_temp_dir(prefix: str = "job") -> Iterator[Path]:
    """Create and yield ``.tmp/<job_id>/`` inside the project, always cleaned up."""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    safe_prefix = sanitize_filename(prefix, max_length=24)
    job_id = f"{safe_prefix}_{uuid.uuid4().hex[:10]}"
    job_dir = TMP_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    logger.debug("Created job temp dir: %s", job_dir)
    try:
        yield job_dir
    finally:
        if job_dir.exists():
            try:
                shutil.rmtree(job_dir)
                logger.debug("Cleaned job temp dir: %s", job_dir)
            except OSError as exc:
                logger.warning("Retrying temp cleanup for %s: %s", job_dir, exc)
                shutil.rmtree(job_dir, ignore_errors=True)


def load_filter_preset(path: Path = FILTER_PRESET_PATH) -> dict[str, Any]:
    """Load the signature filter preset merged with factory defaults."""
    preset = copy.deepcopy(DEFAULT_TRADEMARK_PRESET)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                looks = copy.deepcopy(preset["looks"])
                if isinstance(data.get("looks"), dict):
                    looks.update(data["looks"])
                preset.update(data)
                preset["looks"] = looks
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read %s, using defaults: %s", path, exc)
    return preset


def save_filter_preset(preset: dict[str, Any], path: Path = FILTER_PRESET_PATH) -> None:
    """Persist the signature filter preset to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = copy.deepcopy(DEFAULT_TRADEMARK_PRESET)
    merged.update(preset)
    path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def reset_filter_preset(path: Path = FILTER_PRESET_PATH) -> dict[str, Any]:
    """Restore and save the factory default Meherr Dark Trademark Preset."""
    default_copy = copy.deepcopy(DEFAULT_TRADEMARK_PRESET)
    save_filter_preset(default_copy, path)
    return default_copy


_LOOK_ALIASES: dict[str, str] = {
    "default": "Meherr Dark (Default)",
    "dark": "Meherr Dark (Default)",
    "meherr": "Meherr Dark (Default)",
    "noir": "Noir",
    "bw": "Noir",
    "warm": "Warm Ember",
    "ember": "Warm Ember",
    "teal": "Cold Teal",
    "cold": "Cold Teal",
}


def apply_look_variant(preset: dict[str, Any], look_name: str) -> dict[str, Any]:
    """Return a copy of ``preset`` with a named look variant applied (case-insensitive + aliases)."""
    updated = copy.deepcopy(preset)
    looks = updated.get("looks") or DEFAULT_TRADEMARK_PRESET["looks"]
    raw = str(look_name or "").strip()
    if not raw:
        return updated
    canonical = _LOOK_ALIASES.get(raw.lower(), raw)
    matched_key = next((k for k in looks if k.lower() == canonical.lower()), None)
    if matched_key is not None:
        updated.update(looks[matched_key])
        updated["active_look"] = matched_key
    return updated


def resolve_font_path(
    font_order: tuple[str, ...] = WATERMARK_FONT_ORDER,
    fonts_dir: Path = WINDOWS_FONTS_DIR,
) -> Path | None:
    """Find the first available font from ``font_order`` in ``fonts_dir``."""
    if not fonts_dir.exists():
        logger.warning("Fonts directory not found: %s", fonts_dir)
        return None

    for candidate in font_order:
        direct = fonts_dir / candidate
        if direct.is_file():
            return direct

    lower_map = {p.name.lower(): p for p in fonts_dir.iterdir() if p.is_file()}
    for candidate in font_order:
        match = lower_map.get(candidate.lower())
        if match is not None:
            return match

    # Safe fallback to any common system TTF in fonts_dir
    for fallback in ("arial.ttf", "calibri.ttf", "tahoma.ttf", "verdana.ttf"):
        match = lower_map.get(fallback)
        if match is not None:
            logger.warning(
                "Preferred fonts %s unavailable; falling back to %s",
                font_order,
                match.name,
            )
            return match

    logger.warning("No suitable font found in %s for %s", fonts_dir, font_order)
    return None


def stage_font_for_ffmpeg(
    job_dir: Path,
    font_order: tuple[str, ...] = WATERMARK_FONT_ORDER,
    target_basename: str = "ui_font",
) -> str | None:
    """Copy a resolved font into ``job_dir`` and return its relative filename."""
    font_path = resolve_font_path(font_order)
    if font_path is None:
        return None
    dest_name = f"{target_basename}{font_path.suffix.lower()}"
    dest_path = job_dir / dest_name
    if not dest_path.exists():
        shutil.copy2(font_path, dest_path)
    return dest_name


def escape_drawtext(text: str) -> str:
    """Escape text for FFmpeg ``drawtext=text='...'`` filter arguments."""
    escaped = text.replace("\\", "\\\\")
    escaped = escaped.replace("'", "\\'")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("%", "\\%")
    escaped = escaped.replace("\n", " ")
    return escaped


def compute_foreground_dimensions(
    src_width: int,
    src_height: int,
    target_width: int = REEL_WIDTH,
    target_height: int = REEL_HEIGHT,
) -> tuple[int, int]:
    """Compute even foreground dimensions scaled to fit inside ``target_width x target_height``."""
    if src_width <= 0 or src_height <= 0:
        return target_width, min(target_height, 608)
    if (src_width / src_height) >= (target_width / target_height):
        fg_w = target_width
        fg_h = max(2, int(round((target_width * src_height / src_width) / 2.0)) * 2)
    else:
        fg_h = target_height
        fg_w = max(2, int(round((target_height * src_width / src_height) / 2.0)) * 2)
    return fg_w, fg_h


def create_foreground_mask(
    dest_path: Path,
    width: int,
    height: int,
    rounded_corners: bool = True,
    corner_radius: int = CORNER_RADIUS_PX,
    feather_px: int = FEATHER_PX,
) -> Path:
    """Generate a grayscale alpha mask PNG for rounded corners and feathered edges."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    inset = max(2, feather_px // 2)
    rect = (inset, inset, max(inset + 2, width - 1 - inset), max(inset + 2, height - 1 - inset))
    if rounded_corners and corner_radius > 0:
        draw.rounded_rectangle(rect, radius=corner_radius, fill=255)
    else:
        draw.rectangle(rect, fill=255)
    if feather_px > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=max(1.0, feather_px / 2.5)))
    img.save(dest_path, format="PNG")
    return dest_path


@functools.lru_cache(maxsize=1)
def diagnose_nvenc() -> tuple[bool, str, str]:
    """Probe ``h264_nvenc`` and ``nvidia-smi``, returning ``(ok, reason, gpu_info)``."""
    gpu_info = ""
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            shell=False,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            gpu_info = smi.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=1280x720:d=0.1",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            shell=False,
        )
        if proc.returncode == 0:
            logger.info("NVENC h264_nvenc verified via 1-frame test encode.")
            return True, "Hardware NVENC h264_nvenc active", gpu_info

        err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        nvenc_hints = [
            re.sub(r"^(?:\[[^\]]+\]\s*)+", "", ln).strip()
            for ln in err_lines
            if any(k in ln.lower() for k in ("nvenc", "driver", "minimum required", "cuda", "cannot load"))
            and not any(
                skip in ln.lower()
                for skip in ("stream #", "terminating thread", "task finished", "could not open encoder", "error while opening")
            )
        ]
        nvenc_hints = [h for h in nvenc_hints if h]
        reason = "; ".join(nvenc_hints[:2]) if nvenc_hints else (err_lines[-1] if err_lines else "error")
        logger.info("NVENC unavailable (%s); falling back to libx264.", reason)
        return False, reason, gpu_info
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("NVENC probe failed (%s); falling back to libx264.", exc)
        return False, str(exc), gpu_info


@functools.lru_cache(maxsize=1)
def detect_nvenc() -> bool:
    """Detect whether ``h264_nvenc`` actually works via a 1-frame test encode."""
    ok, _reason, _gpu = diagnose_nvenc()
    return ok


def clear_nvenc_cache() -> None:
    """Clear the cached NVENC probe result."""
    detect_nvenc.cache_clear()
    diagnose_nvenc.cache_clear()


def get_video_encoder_args(use_nvenc: bool | None = None) -> list[str]:
    """Return FFmpeg H.264 High profile encoding flags for 1080p 30fps Reels."""
    nvenc = detect_nvenc() if use_nvenc is None else use_nvenc
    if nvenc:
        codec_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-b:v",
            "14M",
            "-maxrate",
            "18M",
            "-bufsize",
            "28M",
            "-profile:v",
            "high",
        ]
    else:
        codec_args = [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-maxrate",
            "18M",
            "-bufsize",
            "28M",
            "-profile:v",
            "high",
        ]
    return codec_args + [
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(REEL_FPS),
        "-g",
        str(REEL_GOP),
        "-movflags",
        "+faststart",
    ]


def probe_media(path: Path) -> MediaInfo:
    """Inspect video/audio stream metadata using ``ffprobe``."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed for {path}", proc.returncode, proc.stderr)

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(v_stream.get("width", 0)) if v_stream else 0
    height = int(v_stream.get("height", 0)) if v_stream else 0
    codec_name = str(v_stream.get("codec_name", "")) if v_stream else ""

    fps = float(REEL_FPS)
    if v_stream:
        rate_str = v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "30/1"
        if "/" in rate_str:
            num_s, den_s = rate_str.split("/", 1)
            den = float(den_s) or 1.0
            fps = float(num_s) / den
        else:
            fps = float(rate_str)

    duration = float(fmt.get("duration") or (v_stream.get("duration") if v_stream else 0) or 0.0)
    return MediaInfo(
        path=path,
        width=width,
        height=height,
        duration=duration,
        fps=fps,
        has_audio=has_audio,
        codec_name=codec_name,
    )


def format_command_for_display(cmd: list[str]) -> str:
    """Format an argument list cleanly for dry-run display on Windows."""
    return subprocess.list2cmdline([str(c) for c in cmd])


def run_ffmpeg(
    cmd: list[str],
    cwd: Path | None = None,
    total_duration_s: float | None = None,
    progress_cb: ProgressCallback | None = None,
    dry_run: bool = False,
    cancel_event: threading.Event | None = None,
) -> FFmpegResult:
    """Execute FFmpeg safely (no ``shell=True``) with live progress parsing.

    Streams ``-progress pipe:1`` key/value pairs to ``progress_cb(fraction, msg)``
    while draining stderr in a background thread to prevent pipe deadlocks.
    Supports cooperative cancellation via ``cancel_event``.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled before FFmpeg start.")

    full_cmd = [str(c) for c in cmd]
    if "-progress" not in full_cmd:
        # Insert before final output argument (last element) when possible
        if len(full_cmd) > 2:
            full_cmd = full_cmd[:-1] + ["-progress", "pipe:1", "-nostats", full_cmd[-1]]
        else:
            full_cmd = full_cmd + ["-progress", "pipe:1", "-nostats"]

    if dry_run:
        display = format_command_for_display(full_cmd)
        logger.info("[DRY RUN] cwd=%s\n%s", cwd or Path.cwd(), display)
        return FFmpegResult(returncode=0, command=full_cmd, dry_run=True)

    logger.debug("Running FFmpeg (cwd=%s): %s", cwd, format_command_for_display(full_cmd))

    proc = subprocess.Popen(
        full_cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)

    stderr_lines: list[str] = []
    cancel_stop = threading.Event()
    cancelled_by_event = threading.Event()

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line.rstrip("\r\n"))

    def _watch_cancel() -> None:
        assert cancel_event is not None
        while not cancel_stop.is_set():
            if cancel_event.is_set():
                cancelled_by_event.set()
                try:
                    if proc.poll() is None:
                        proc.kill()
                except OSError:
                    pass
                break
            cancel_stop.wait(0.2)

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    cancel_thread: threading.Thread | None = None
    if cancel_event is not None:
        cancel_thread = threading.Thread(target=_watch_cancel, daemon=True)
        cancel_thread.start()

    try:
        if proc.stdout is not None:
            out_time_us = 0
            speed_txt = ""
            for raw_line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled_by_event.set()
                    try:
                        if proc.poll() is None:
                            proc.kill()
                    except OSError:
                        pass
                    break
                line = raw_line.strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key == "out_time_us":
                    try:
                        out_time_us = max(0, int(val))
                    except ValueError:
                        pass
                elif key == "speed":
                    speed_txt = val
                elif key == "progress":
                    if progress_cb is not None:
                        elapsed_s = out_time_us / 1_000_000.0
                        if val == "end":
                            progress_cb(1.0, "Encoding complete")
                        elif total_duration_s and total_duration_s > 0:
                            frac = min(0.99, max(0.0, elapsed_s / total_duration_s))
                            progress_cb(frac, f"Rendering {elapsed_s:.1f}s / {total_duration_s:.1f}s ({speed_txt})")
                        else:
                            progress_cb(0.5, f"Rendering {elapsed_s:.1f}s ({speed_txt})")

        returncode = proc.wait()
    finally:
        cancel_stop.set()
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
        err_thread.join(timeout=5.0)
        if cancel_thread is not None:
            cancel_thread.join(timeout=2.0)

    stderr_text = "\n".join(stderr_lines[-40:])

    if cancelled_by_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
        raise JobCancelledError("FFmpeg render cancelled by user.")

    if returncode != 0:
        logger.error("FFmpeg exited with code %s:\n%s", returncode, stderr_text)
        raise FFmpegError(f"FFmpeg failed with exit code {returncode}", returncode, stderr_text)

    return FFmpegResult(returncode=returncode, command=full_cmd, stderr=stderr_text)


def _clamp_grain(grain: Any) -> int:
    try:
        val = int(round(float(grain)))
    except (TypeError, ValueError):
        val = GRAIN_DEFAULT
    return max(GRAIN_MIN, min(GRAIN_MAX, val))


def _build_beat_zoom_expr(
    beat_times_s: Sequence[float],
    strength: float = 0.045,
    decay_s: float = 0.22,
    max_beats: int = 28,
) -> str:
    """Build an FFmpeg ``crop`` zoom-factor expression ``1 + pulse(t)`` synced to beats."""
    clean: list[float] = []
    for b in sorted(float(x) for x in beat_times_s):
        if b < 0.0:
            continue
        if not clean or (b - clean[-1]) >= 0.32:
            clean.append(b)
    if not clean:
        return ""
    if len(clean) > max_beats:
        step = len(clean) / max_beats
        clean = [clean[int(i * step)] for i in range(max_beats)]
    terms = [
        f"between(t,{b:.2f},{b + decay_s:.2f})*(1-(t-{b:.2f})/{decay_s:.2f})"
        for b in clean
    ]
    return f"1+{strength:.3f}*({'+'.join(terms)})"


def build_filter_graph(
    preset: dict[str, Any],
    mode: str = "youtube",
    options: dict[str, Any] | None = None,
) -> FilterGraphSpec:
    """Build the ordered Meherr Dark Trademark Filter graph for FFmpeg.

    Order enforced:
      1. Framing (16:9 blur/solid/smart-crop OR 9:16 portrait fit)
      2. Grade (``eq`` + ``colorbalance``, or optional ``lut3d`` override)
      3. Vignette + sharpen (``vignette``, ``unsharp``)
      4. Grain (``noise`` at final 1080x1920 resolution, BEFORE text/subtitles)
      5. Hook text (optional, max 6 words, 0.0-1.8s in upper safe zone)
      6. Subtitles (optional ``ass`` filter)
      7. Watermark (optional ``@meherr.verse`` inside safe zone below frame)
      8. Loop crossfade (optional 0.5s ``xfade``)
    """
    opts = dict(options or {})
    fmt_spec = get_format_spec(str(opts.get("format_mode") or preset.get("format_mode") or "reel"))
    out_w = int(fmt_spec["width"])
    out_h = int(fmt_spec["height"])
    safe_y_min = int(fmt_spec["safe_y_min"])
    hook_y = int(fmt_spec["hook_y"])
    wm_y_full = int(fmt_spec["watermark_y_full"])
    center_x = int(fmt_spec["center_x"])

    input_label = str(opts.get("input_label", "0:v"))
    next_input_idx = int(opts.get("next_input_index", 1))
    job_dir: Path | None = opts.get("job_dir")
    src_width = int(opts.get("src_width", 1920))
    src_height = int(opts.get("src_height", 1080))
    duration_s = float(opts.get("duration_s", 0.0))

    extra_inputs: list[list[str]] = []
    staged_notes: list[str] = []
    chains: list[str] = []

    is_portrait_mode = mode in ("silent", "portrait", "portrait_9_16") or (
        src_width > 0 and src_height > 0 and (src_width / src_height) <= 0.7
    )
    smart_crop = bool(preset.get("smart_crop", False))
    backdrop = str(preset.get("backdrop", "blur")).lower()

    # Optional pre-framing filter (e.g. zoompan for silent image inputs)
    pre_filter = str(opts.get("pre_filter", "") or "").strip()
    if pre_filter:
        chains.append(f"[{input_label}]{pre_filter}[v_pre]")
        input_label = "v_pre"

    # ------------------------------------------------------------------
    # 1. Framing -> produces [v_framed] at out_w x out_h
    # ------------------------------------------------------------------
    fg_w, fg_h = compute_foreground_dimensions(src_width, src_height, out_w, out_h)

    if is_portrait_mode or smart_crop:
        chains.append(
            f"[{input_label}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{out_h},setsar=1,fps={REEL_FPS}[v_framed]"
        )
        watermark_y = wm_y_full
    elif backdrop == "solid":
        bg_color = str(preset.get("solid_bg_color", SOLID_BG_COLOR))
        chains.append(
            f"[{input_label}]scale={fg_w}:{fg_h}:flags=lanczos,"
            f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color={bg_color},"
            f"setsar=1,fps={REEL_FPS}[v_framed]"
        )
        fg_bottom = (out_h + fg_h) // 2
        watermark_y = (
            min(wm_y_full, fg_bottom + 20) if fg_h <= int(out_h * 0.72) else wm_y_full
        )
    else:
        blur_sigma = int(preset.get("blur_sigma", BLUR_SIGMA))
        blur_bright = float(preset.get("blur_brightness", BLUR_BRIGHTNESS))
        blur_sat = float(preset.get("blur_saturation", BLUR_SATURATION))
        rounded = bool(preset.get("rounded_corners", True))
        radius = int(preset.get("corner_radius", CORNER_RADIUS_PX))
        feather = int(preset.get("feather_px", FEATHER_PX))

        mask_idx = next_input_idx
        next_input_idx += 1
        mask_filename = "fg_mask.png"
        if job_dir is not None:
            create_foreground_mask(
                job_dir / mask_filename,
                width=fg_w,
                height=fg_h,
                rounded_corners=rounded,
                corner_radius=radius,
                feather_px=feather,
            )
        else:
            staged_notes.append(f"stage:{mask_filename}({fg_w}x{fg_h})")
        extra_inputs.append(["-i", mask_filename])

        chains.append(f"[{input_label}]fps={REEL_FPS},split=2[bg_src][fg_src]")
        chains.append(
            f"[bg_src]scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{out_h},setsar=1,"
            f"gblur=sigma={blur_sigma},eq=brightness={blur_bright:.3f}:saturation={blur_sat:.3f}[v_bg]"
        )
        chains.append(
            f"[fg_src]scale={fg_w}:{fg_h}:flags=lanczos,setsar=1,format=yuva420p[v_fg]"
        )
        chains.append(
            f"[{mask_idx}:v]format=gray,loop=loop=-1:size=1:start=0[v_mask]"
        )
        chains.append("[v_fg][v_mask]alphamerge[v_fg_alpha]")
        chains.append(
            "[v_bg][v_fg_alpha]overlay=(W-w)/2:(H-h)/2:shortest=1,format=yuv420p[v_framed]"
        )
        fg_bottom = (out_h + fg_h) // 2
        watermark_y = (
            min(wm_y_full, fg_bottom + 20) if fg_h <= int(out_h * 0.72) else wm_y_full
        )

    cur = "v_framed"

    beat_zoom_enabled = bool(opts.get("beat_zoom", False))
    beat_times_raw = opts.get("beat_times_s") or []
    if beat_zoom_enabled and beat_times_raw:
        zoom_expr = _build_beat_zoom_expr(beat_times_raw)
        if zoom_expr:
            chains.append(
                f"[{cur}]scale=w='trunc(iw*({zoom_expr})/2)*2':h='trunc(ih*({zoom_expr})/2)*2':"
                f"eval=frame:flags=bilinear,crop={out_w}:{out_h}:(iw-{out_w})/2:(ih-{out_h})/2[v_bzoom]"
            )
            cur = "v_bzoom"

    if bool(opts.get("char_zoom", False)):
        from core.cinema_fx import build_char_zoom_filter

        cx_norm, cy_norm = opts.get("char_center", (0.5, 0.42))
        cz_filter = build_char_zoom_filter(
            out_w=out_w,
            out_h=out_h,
            duration_s=duration_s or 15.0,
            cx_norm=float(cx_norm),
            cy_norm=float(cy_norm),
        )
        chains.append(f"[{cur}]{cz_filter}[v_czoom]")
        cur = "v_czoom"

    # ------------------------------------------------------------------
    # 2. Grade (eq + colorbalance, or optional .cube LUT)
    # ------------------------------------------------------------------
    lut_raw = str(preset.get("lut_path", "") or "").strip()
    lut_filter: str | None = None
    if lut_raw:
        lut_src = Path(lut_raw)
        if lut_src.is_file():
            lut_rel = "grade_lut.cube"
            if job_dir is not None:
                shutil.copy2(lut_src, job_dir / lut_rel)
            else:
                staged_notes.append(f"stage:{lut_rel}")
            lut_filter = f"lut3d=file={lut_rel}"
        else:
            logger.warning("Configured LUT not found (%s); using manual grade.", lut_raw)

    if lut_filter is not None:
        grade_chain = lut_filter
    else:
        bright = float(preset.get("brightness", -0.06))
        contrast = float(preset.get("contrast", 1.08))
        sat = float(preset.get("saturation", 0.90))
        bs = float(preset.get("colorbalance_bs", 0.03))
        gs = float(preset.get("colorbalance_gs", preset.get("colorbalance_ms", -0.01)))
        rs = float(preset.get("colorbalance_rs", -0.02))
        grade_chain = (
            f"eq=brightness={bright:.3f}:contrast={contrast:.3f}:saturation={sat:.3f},"
            f"colorbalance=bs={bs:.3f}:gs={gs:.3f}:rs={rs:.3f}"
        )

    # ------------------------------------------------------------------
    # 3. Vignette + sharpen
    # ------------------------------------------------------------------
    vignette_parts: list[str] = []
    if preset.get("vignette_enabled", True):
        vig_angle = str(preset.get("vignette_angle", VIGNETTE_EXPR))
        vignette_parts.append(f"vignette={vig_angle}")
    unsharp_amt = float(preset.get("unsharp_amount", UNSHARP_DEFAULT))
    if unsharp_amt > 0:
        vignette_parts.append(f"unsharp=5:5:{unsharp_amt:.2f}:5:5:0.0")

    # ------------------------------------------------------------------
    # 4. Grain (at final 1080x1920 AFTER scale/grade/vignette, BEFORE text)
    # ------------------------------------------------------------------
    grain_val = _clamp_grain(preset.get("grain", GRAIN_DEFAULT))
    grain_part = f"noise=alls={grain_val}:allf=t+u"

    look_parts = [grade_chain] + vignette_parts + [grain_part]
    chains.append(f"[{cur}]{','.join(look_parts)}[v_graded]")
    cur = "v_graded"

    # ------------------------------------------------------------------
    # 4b. Optional silent-builder / custom kinetic text overlay layers
    #     Placed after grain so typography stays crisp, before hook/watermark.
    # ------------------------------------------------------------------
    kinetic_layers = opts.get("kinetic_layers") or []
    for k_i, layer in enumerate(kinetic_layers):
        ov_idx = next_input_idx
        next_input_idx += 1
        fname = layer.filename if hasattr(layer, "filename") else layer["filename"]
        lx = int(layer.x if hasattr(layer, "x") else layer["x"])
        ly = int(layer.y if hasattr(layer, "y") else layer["y"])
        lstart = float(layer.start_s if hasattr(layer, "start_s") else layer.get("start_s", 0.0))
        lfade = float(layer.fade_s if hasattr(layer, "fade_s") else layer.get("fade_s", 0.35))
        lslide = int(layer.slide_px if hasattr(layer, "slide_px") else layer.get("slide_px", 0))
        is_scrim = bool(layer.is_scrim if hasattr(layer, "is_scrim") else layer.get("is_scrim", False))

        in_args = ["-loop", "1"]
        if duration_s > 0:
            in_args.extend(["-t", f"{duration_s:.3f}"])
        in_args.extend(["-i", str(fname)])
        extra_inputs.append(in_args)

        k_lbl = f"v_kl_{k_i}"
        k_out = f"v_kout_{k_i}"
        chains.append(
            f"[{ov_idx}:v]format=rgba,fade=t=in:st={lstart:.3f}:d={lfade:.3f}:alpha=1[{k_lbl}]"
        )
        if is_scrim or lslide <= 0:
            chains.append(
                f"[{cur}][{k_lbl}]overlay=x={lx}:y={ly}:enable='gte(t,{lstart:.3f})':shortest=1[{k_out}]"
            )
        else:
            y_expr = f"{ly}+{lslide}*pow(1-min(1,max(0,(t-{lstart:.3f})/{lfade:.3f})),3)"
            chains.append(
                f"[{cur}][{k_lbl}]overlay=x={lx}:y='{y_expr}':enable='gte(t,{lstart:.3f})':shortest=1[{k_out}]"
            )
        cur = k_out

    overlay_spec = opts.get("text_overlay")
    if isinstance(overlay_spec, dict) and overlay_spec.get("filename"):
        ov_idx = next_input_idx
        next_input_idx += 1
        extra_inputs.append(["-loop", "1", "-i", str(overlay_spec["filename"])])
        chains.append(
            f"[{cur}][{ov_idx}:v]overlay=0:0:shortest=1[v_kinetic]"
        )
        cur = "v_kinetic"

    # ------------------------------------------------------------------
    # Resolve font once if Hook or Watermark is active
    # ------------------------------------------------------------------
    hook_enabled = bool(preset.get("hook_enabled", True))
    raw_hook = str(opts.get("hook_text", preset.get("hook_text", "")) or "").strip()
    hook_words = raw_hook.split()[:HOOK_MAX_WORDS]
    hook_text = " ".join(hook_words)

    watermark_enabled = bool(preset.get("watermark_enabled", True))
    watermark_text = str(preset.get("watermark_text", WATERMARK_TEXT_DEFAULT) or WATERMARK_TEXT_DEFAULT).strip()
    watermark_alpha = float(preset.get("watermark_alpha", WATERMARK_ALPHA_DEFAULT))

    font_rel: str | None = None
    if (hook_enabled and hook_text) or (watermark_enabled and watermark_text):
        if job_dir is not None:
            font_rel = stage_font_for_ffmpeg(job_dir, WATERMARK_FONT_ORDER, "ui_font")
        else:
            resolved = resolve_font_path(WATERMARK_FONT_ORDER)
            if resolved is not None:
                font_rel = f"ui_font{resolved.suffix.lower()}"
                staged_notes.append(f"stage:{font_rel}")

    font_opt = f"fontfile={font_rel}:" if font_rel else ""

    # ------------------------------------------------------------------
    # 5. Hook text (max 6 words, 0.0-1.8s, upper third of safe zone)
    # ------------------------------------------------------------------
    ass_filename = opts.get("ass_filename")
    suppress_hook_for_ass = bool(ass_filename and opts.get("top_title_in_ass", False))
    if hook_enabled and hook_text and not suppress_hook_for_ass:
        esc_hook = escape_drawtext(hook_text)
        alpha_expr = (
            f"if(lt(t,{HOOK_FADE_IN_S}),t/{HOOK_FADE_IN_S},"
            f"if(lt(t,{HOOK_DURATION_S - HOOK_FADE_OUT_S:.2f}),1,"
            f"max(0,({HOOK_DURATION_S:.2f}-t)/{HOOK_FADE_OUT_S})))"
        )
        chains.append(
            f"[{cur}]drawtext={font_opt}text='{esc_hook}':"
            f"fontsize=48:fontcolor=white:alpha='{alpha_expr}':"
            f"shadowcolor=black@0.75:shadowx=0:shadowy=3:"
            f"borderw=1:bordercolor=black@0.4:"
            f"x={center_x}-tw/2:y={hook_y}:"
            f"enable='between(t,0,{HOOK_DURATION_S:.2f})'[v_hook]"
        )
        cur = "v_hook"

    # ------------------------------------------------------------------
    # 6. Subtitles (optional ASS file relative to cwd=.tmp/<job_id>/, bundled fonts in ./fonts)
    # ------------------------------------------------------------------
    nosubs_label = ""
    if ass_filename:
        if job_dir is not None:
            from core.subtitle_style import stage_subtitle_fonts

            stage_subtitle_fonts(job_dir)
        else:
            staged_notes.append("stage:fonts")
        if bool(opts.get("emit_nosubs", False)):
            chains.append(f"[{cur}]split=2[v_pre_sub][v_nosubs_raw]")
            chains.append("[v_nosubs_raw]format=yuv420p[v_nosubs]")
            chains.append(f"[v_pre_sub]ass=filename={ass_filename}:fontsdir=fonts[v_sub]")
            nosubs_label = "[v_nosubs]"
        else:
            chains.append(f"[{cur}]ass=filename={ass_filename}:fontsdir=fonts[v_sub]")
        cur = "v_sub"

    # ------------------------------------------------------------------
    # 6b. Minimalist audio-reactive visualizer bar (optional, above watermark)
    # ------------------------------------------------------------------
    viz_audio_label = str(opts.get("viz_audio_label", "") or "").strip()
    if bool(opts.get("visualizer", False)) and viz_audio_label:
        viz_y = max(safe_y_min + 20, watermark_y - 54)
        chains.append(
            f"[{viz_audio_label}]showwaves=s=680x40:mode=cline:colors=white@0.58:rate={REEL_FPS},format=rgba[v_viz]"
        )
        chains.append(
            f"[{cur}][v_viz]overlay=x=(W-w)/2:y={viz_y}:shortest=1[v_viz_out]"
        )
        cur = "v_viz_out"

    # ------------------------------------------------------------------
    # 7. Watermark (@meherr.verse inside safe zone below frame)
    # ------------------------------------------------------------------
    if watermark_enabled and watermark_text:
        esc_wm = escape_drawtext(watermark_text)
        chains.append(
            f"[{cur}]drawtext={font_opt}text='{esc_wm}':"
            f"fontsize=26:fontcolor=white@{watermark_alpha:.2f}:"
            f"shadowcolor=black@0.45:shadowx=0:shadowy=2:"
            f"x={center_x}-tw/2:y={watermark_y}[v_wm]"
        )
        cur = "v_wm"

    # ------------------------------------------------------------------
    # 8. Optional video fade-in / fade-out & Loop crossfade
    # ------------------------------------------------------------------
    fade_in_s = float(opts.get("fade_in_s", 0.0) or 0.0)
    fade_out_s = float(opts.get("fade_out_s", 0.0) or 0.0)
    default_loop = mode in ("silent", "portrait", "portrait_9_16")
    loop_enabled = bool(opts.get("loop_crossfade", preset.get("loop_crossfade", default_loop)))
    if loop_enabled and duration_s > (LOOP_CROSSFADE_S * 3.0):
        fade_d = LOOP_CROSSFADE_S
        offset = max(0.5, duration_s - fade_d)
        chains.append(f"[{cur}]format=yuv420p,settb=AVTB,split=2[lp_main0][lp_head0]")
        chains.append(f"[lp_main0]trim=start=0:end={duration_s:.3f},setpts=PTS-STARTPTS[lp_main]")
        chains.append(f"[lp_head0]trim=start=0:end={fade_d:.3f},setpts=PTS-STARTPTS[lp_head]")
        chains.append(
            f"[lp_main][lp_head]xfade=transition=fade:duration={fade_d:.3f}:offset={offset:.3f},format=yuv420p[v_looped]"
        )
        cur = "v_looped"

    fade_parts: list[str] = []
    if fade_in_s > 0 and duration_s > fade_in_s:
        fade_parts.append(f"fade=t=in:st=0:d={fade_in_s:.3f}")
    if fade_out_s > 0 and duration_s > fade_out_s + 0.2:
        fade_st = max(0.0, duration_s - fade_out_s)
        fade_parts.append(f"fade=t=out:st={fade_st:.3f}:d={fade_out_s:.3f}")
    if fade_parts:
        chains.append(f"[{cur}]{','.join(fade_parts)},format=yuv420p[v_out]")
        cur = "v_out"
    else:
        chains.append(f"[{cur}]format=yuv420p[v_out]")
        cur = "v_out"

    return FilterGraphSpec(
        filter_complex=";".join(chains),
        output_label=f"[{cur}]",
        extra_inputs=extra_inputs,
        staged_notes=staged_notes,
        fg_width=fg_w,
        fg_height=fg_h,
        nosubs_label=nosubs_label,
    )


def render_single_frame_preview(
    input_path: Path,
    output_jpg: Path,
    preset: dict[str, Any],
    mode: str = "youtube",
    timestamp_s: float = 0.0,
    hook_text: str = "",
) -> Path:
    """Render a single 1080x1920 preview JPEG (<2s) for the Streamlit sidebar."""
    info = probe_media(input_path)
    is_image = input_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    with job_temp_dir("preview") as job_dir:
        local_src = f"src{input_path.suffix.lower()}"
        shutil.copy2(input_path, job_dir / local_src)

        opts: dict[str, Any] = {
            "job_dir": job_dir,
            "src_width": info.width or 1920,
            "src_height": info.height or 1080,
            "duration_s": 0.0,
            "hook_text": hook_text,
            "loop_crossfade": False,
        }
        spec = build_filter_graph(preset, mode=mode, options=opts)

        cmd: list[str] = ["ffmpeg", "-hide_banner", "-y"]
        if is_image:
            cmd.extend(["-loop", "1", "-t", "0.2", "-i", local_src])
        else:
            if timestamp_s > 0:
                cmd.extend(["-ss", f"{timestamp_s:.3f}"])
            cmd.extend(["-i", local_src])

        for extra in spec.extra_inputs:
            cmd.extend(extra)

        out_rel = "preview_out.jpg"
        cmd.extend([
            "-filter_complex",
            spec.filter_complex,
            "-map",
            spec.output_label,
            "-frames:v",
            "1",
            "-q:v",
            "3",
            out_rel,
        ])
        run_ffmpeg(cmd, cwd=job_dir)
        output_jpg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(job_dir / out_rel, output_jpg)
    return output_jpg


def extract_cover_frame(
    video_path: Path,
    output_jpg: Path,
    timestamp_s: float = 1.2,
) -> Path:
    """Extract a high-quality JPEG cover frame from a rendered reel."""
    info = probe_media(video_path)
    safe_t = min(max(0.0, timestamp_s), max(0.0, info.duration - 0.1))
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    with job_temp_dir("cover") as job_dir:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-ss",
            f"{safe_t:.3f}",
            "-i",
            str(video_path.resolve()),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "cover.jpg",
        ]
        run_ffmpeg(cmd, cwd=job_dir)
        shutil.copy2(job_dir / "cover.jpg", output_jpg)
    return output_jpg


def extract_best_cover_frame(
    video_path: Path,
    output_jpg: Path,
    min_time_s: float = 1.0,
) -> Path:
    """Pick the sharpest, best-exposed frame at least ``min_time_s`` in and save as JPEG."""
    import numpy as np

    info = probe_media(video_path)
    duration = max(0.0, float(info.duration or 0.0))
    if duration <= min_time_s + 0.3:
        fallback_t = max(0.0, min(min_time_s, duration * 0.5))
        return extract_cover_frame(video_path, output_jpg, timestamp_s=fallback_t)

    start_t = max(min_time_s, 1.0)
    end_t = max(start_t + 0.2, duration - 0.5)
    sample_w, sample_h = 270, 480
    sample_fps = 1.0
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_t:.3f}",
        "-to",
        f"{end_t:.3f}",
        "-i",
        str(video_path.resolve()),
        "-vf",
        f"fps={sample_fps},scale={sample_w}:{sample_h}:flags=fast_bilinear",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    best_t = start_t + (end_t - start_t) * 0.35
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, timeout=30)
        if proc.returncode == 0 and proc.stdout:
            frame_bytes = sample_w * sample_h * 3
            n_frames = len(proc.stdout) // frame_bytes
            if n_frames > 0:
                buf = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
                frames = buf.reshape(n_frames, sample_h, sample_w, 3)
                # Focus on center band where the 16:9 subject sits inside 1080x1920
                y0, y1 = int(sample_h * 0.28), int(sample_h * 0.72)
                best_score = -1.0
                for idx in range(n_frames):
                    crop = frames[idx, y0:y1, :, :].astype(np.float32)
                    gray = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
                    # Discrete 4-neighbor Laplacian variance for sharpness
                    lap = (
                        gray[:-2, 1:-1]
                        + gray[2:, 1:-1]
                        + gray[1:-1, :-2]
                        + gray[1:-1, 2:]
                        - 4.0 * gray[1:-1, 1:-1]
                    )
                    sharpness = float(np.var(lap))
                    mean_luma = float(np.mean(gray)) / 255.0
                    # Prefer mid-bright frames (peak near 0.42) and penalize near-black/washed frames
                    brightness_score = max(0.05, 1.0 - abs(mean_luma - 0.42) * 2.1)
                    if mean_luma < 0.06 or mean_luma > 0.92:
                        brightness_score *= 0.2
                    score = np.log1p(sharpness) * brightness_score
                    if score > best_score:
                        best_score = score
                        best_t = start_t + idx / sample_fps
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Cover frame analysis fallback (%s)", exc)

    return extract_cover_frame(video_path, output_jpg, timestamp_s=max(min_time_s, best_t))


def render_editorial_cover(
    cover_path: Path,
    song_title: str,
    watermark_text: str = WATERMARK_TEXT_DEFAULT,
) -> Path:
    """Overlay a clean editorial title & brand badge onto ``cover_path`` inside the safe zone."""
    title = str(song_title or "").strip()
    if not title or not cover_path.is_file():
        return cover_path

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return cover_path

    img = Image.open(cover_path).convert("RGBA")
    w, h = img.size

    # Subtle bottom gradient scrim in the lower safe-zone band
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    scrim_top = int(h * 0.62)
    scrim_bottom = int(h * 0.84)
    for y in range(scrim_top, scrim_bottom):
        t = (y - scrim_top) / max(1, scrim_bottom - scrim_top)
        alpha = int(175 * (t ** 1.4))
        draw_ov.line([(0, y), (w, y)], fill=(8, 8, 12, alpha))
    for y in range(scrim_bottom, h):
        draw_ov.line([(0, y), (w, y)], fill=(8, 8, 12, 175))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)
    font_path = resolve_font_path(WATERMARK_FONT_ORDER)
    title_font_size = max(36, int(w * 0.044))
    wm_font_size = max(22, int(w * 0.024))
    try:
        title_font = ImageFont.truetype(str(font_path), title_font_size) if font_path else ImageFont.load_default()
        wm_font = ImageFont.truetype(str(font_path), wm_font_size) if font_path else ImageFont.load_default()
    except OSError:
        title_font = ImageFont.load_default()
        wm_font = ImageFont.load_default()

    # Wrap song title to max 2 lines inside safe width
    max_text_w = int(w * 0.78)
    words = title.split()
    lines: list[str] = []
    cur_line = ""
    for word in words:
        cand = f"{cur_line} {word}".strip()
        bbox = draw.textbbox((0, 0), cand, font=title_font)
        if bbox[2] - bbox[0] <= max_text_w or not cur_line:
            cur_line = cand
        else:
            lines.append(cur_line)
            cur_line = word
            if len(lines) >= 2:
                break
    if cur_line and len(lines) < 2:
        lines.append(cur_line)
    if len(lines) == 2 and len(" ".join(lines).split()) < len(words):
        lines[1] = lines[1].rstrip(" .") + "…"

    line_h = int(title_font_size * 1.28)
    base_y = int(h * 0.72) - ((len(lines) - 1) * line_h) // 2
    for idx, ln in enumerate(lines):
        bbox = draw.textbbox((0, 0), ln, font=title_font)
        tw = bbox[2] - bbox[0]
        tx = (w - tw) // 2
        ty = base_y + idx * line_h
        draw.text((tx, ty + 2), ln, font=title_font, fill=(0, 0, 0, 190))
        draw.text((tx, ty), ln, font=title_font, fill=(255, 255, 255, 245))

    wm = str(watermark_text or "").strip()
    if wm:
        wb = draw.textbbox((0, 0), wm, font=wm_font)
        ww = wb[2] - wb[0]
        wy = base_y + len(lines) * line_h + 14
        draw.text(((w - ww) // 2, wy), wm, font=wm_font, fill=(220, 220, 230, 195))

    img.convert("RGB").save(cover_path, format="JPEG", quality=93)
    return cover_path
