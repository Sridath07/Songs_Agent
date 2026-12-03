"""One-tap YouTube-to-Reel pipeline shared by Telegram bot, CLI, and Streamlit."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from config.constants import (
    DEFAULT_MAX_VIDEO_DURATION_S,
    FIXSUBS_CACHE_DIR,
    GRAIN_DEFAULT,
    GRAIN_MAX,
    GRAIN_MIN,
    HOOK_MAX_WORDS,
    MIN_SOURCE_HEIGHT,
    READY_TO_POST_ROOT,
    REEL_FPS,
    REEL_GOP,
    REEL_HEIGHT,
    REEL_WIDTH,
    SERVER_CONFIG_PATH,
    SUBTITLE_MIN_CONFIDENCE_DEFAULT,
    SUBTITLE_POS_DEFAULT,
    SUBTITLE_STYLE_DEFAULT,
    TELEGRAM_TARGET_MB_DEFAULT,
    VIDEO_FADE_IN_S,
    VIDEO_FADE_OUT_S,
    WATERMARK_TEXT_DEFAULT,
    get_format_spec,
)
from core.beat_utils import decode_audio_mono_16k, detect_beats_in_window
from core.captions import build_one_tap_caption_bundle, format_clip_clock, record_history_entry
from core.ffmpeg_utils import (
    JobCancelledError,
    MediaInfo,
    apply_look_variant,
    build_filter_graph,
    detect_nvenc,
    extract_best_cover_frame,
    format_command_for_display,
    get_video_encoder_args,
    job_temp_dir,
    load_filter_preset,
    parse_timestamp,
    probe_media,
    render_editorial_cover,
    run_ffmpeg,
    sanitize_filename,
)
from core.subtitles import (
    LyricBlock,
    SubtitlePrepResult,
    generate_ass_file,
    normalize_subtitle_style,
    parse_lyric_blocks,
    prepare_clip_subtitles,
    save_lyrics_cache,
    shift_lyric_timings,
)
from core.youtube_clipper import (
    WindowCandidate,
    YouTubeMetadata,
    download_audio_for_analysis,
    download_hq_range,
    extract_youtube_info,
    find_candidate_windows,
    search_youtube_songs,
)

logger = logging.getLogger("meherr_reel_studio.pipeline")

ProgressStageCallback = Callable[[str, float, str], None]

_BRACKET_NOISE_RE = re.compile(
    r"[\(\[\{]\s*(?:"
    r"official[^)\]\}]*|lyrical?[^)\]\}]*|full\s+(?:video|song|audio|hd)[^)\]\}]*|"
    r"video\s+song[^)\]\}]*|audio[^)\]\}]*|4k[^)\]\}]*|8k[^)\]\}]*|uhd[^)\]\}]*|"
    r"hd[^)\]\}]*|1080p[^)\]\}]*|hdr[^)\]\}]*|teaser[^)\]\}]*|trailer[^)\]\}]*|"
    r"promo[^)\]\}]*|jukebox[^)\]\}]*|slowed[^)\]\}]*|lofi[^)\]\}]*|lo-fi[^)\]\}]*|"
    r"from\s+[\"']?[^)\]\}]*|telugu[^)\]\}]*|hindi[^)\]\}]*|tamil[^)\]\}]*|"
    r"malayalam[^)\]\}]*|kannada[^)\]\}]*|english[^)\]\}]*|ft\.?[^)\]\}]*|"
    r"feat\.?[^)\]\}]*|featuring[^)\]\}]*|remaster(?:ed)?[^)\]\}]*|visualizer[^)\]\}]*"
    r")\s*[\)\]\}]",
    re.IGNORECASE,
)
_EMPTY_BRACKETS_RE = re.compile(r"[\(\[\{]\s*[\)\]\}]")
_FEAT_TAIL_RE = re.compile(
    r"\b(?:ft\.?|feat\.?|featuring)\b[^|\-–—\n]*",
    re.IGNORECASE,
)
_STANDALONE_NOISE_RE = re.compile(
    r"\b(?:"
    r"official\s+music\s+video|official\s+video|official\s+audio|official\s+lyric(?:al)?\s+video|"
    r"full\s+video\s+song|full\s+audio\s+song|full\s+song|video\s+song|lyrical\s+video|"
    r"4k\s+video|hd\s+video|4k|8k|uhd|1080p|hdr|dolby\s+atmos|music\s+video"
    r")\b",
    re.IGNORECASE,
)
_CHANNEL_LABEL_TOKENS = frozenset(
    {
        "t-series",
        "tseries",
        "t-series telugu",
        "sony music",
        "sony music south",
        "sony music india",
        "aditya music",
        "lahari music",
        "saregama",
        "saregama telugu",
        "think music",
        "think music india",
        "zee music",
        "zee music company",
        "tips official",
        "junglee music",
        "mango music",
        "vevo",
        "official",
        "topic",
    }
)


@dataclass(slots=True)
class JobResult:
    """Complete result returned by ``run_one_tap``."""

    job_id: str
    folder_path: Path | None
    reel_path: Path
    telegram_reel_path: Path | None
    cover_path: Path
    caption_path: Path
    info_path: Path
    title: str
    url: str
    song: str
    hook_text: str
    chosen_window: WindowCandidate
    candidates: list[WindowCandidate]
    option_index: int
    source_duration_s: float
    clip_duration_s: float
    encoder_used: str
    reel_size_bytes: int = 0
    telegram_size_bytes: int = 0
    telegram_skip_reason: str = ""
    short_caption: str = ""
    poetic_caption: str = ""
    cta_caption: str = ""
    hashtags: list[str] = field(default_factory=list)
    hashtags_line: str = ""
    subtitles_requested: bool = False
    subtitles_enabled: bool = False
    subtitles_status: str = "off"
    caption_source: str = "off"
    caption_lang: str = ""
    subtitles_ass_path: Path | None = None
    subtitles_json_path: Path | None = None
    subtitles_txt_path: Path | None = None
    subtitle_mode: str = "off"
    subtitle_confidence: int = 0
    subtitle_style: str = SUBTITLE_STYLE_DEFAULT
    subtitle_pos: str = SUBTITLE_POS_DEFAULT
    subtitle_offset_s: float = 0.0
    subtitle_phrases: list[dict[str, Any]] = field(default_factory=list)
    format_mode: str = "reel"
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False
    ffmpeg_command: str = ""
    filter_graph: str = ""


def clean_song_title(title: str, channel: str = "") -> str:
    """Clean noisy YouTube music video titles into ``Song - Artist`` or cleaned title.

    Never invents missing artist names; falls back to cleaned title when unclear.
    """
    raw = str(title or "").strip()
    if not raw:
        return "Untitled"

    cleaned = _BRACKET_NOISE_RE.sub(" ", raw)
    cleaned = _EMPTY_BRACKETS_RE.sub(" ", cleaned)
    cleaned = _FEAT_TAIL_RE.sub(" ", cleaned)
    cleaned = _STANDALONE_NOISE_RE.sub(" ", cleaned)

    chan_norm = re.sub(r"\s+", " ", str(channel or "")).strip().lower()
    if chan_norm.endswith(" - topic"):
        chan_norm = chan_norm[:-8].strip()

    # Split on pipes first, then dashes
    pipe_parts = [re.sub(r"\s+", " ", p).strip(" -–—•·|/") for p in cleaned.split("|")]
    segments: list[str] = []
    for part in pipe_parts:
        if not part:
            continue
        subparts = [
            re.sub(r"\s+", " ", sp).strip(" -–—•·/")
            for sp in re.split(r"\s+[–—-]\s+", part)
        ]
        for sp in subparts:
            if not sp:
                continue
            low = sp.lower()
            if low in _CHANNEL_LABEL_TOKENS:
                continue
            if chan_norm and low == chan_norm and len(pipe_parts) > 1:
                continue
            if any(lbl in low for lbl in ("t-series", "sony music", "aditya music", "lahari music", "saregama", "think music", "zee music")):
                continue
            if low not in {s.lower() for s in segments}:
                segments.append(sp)

    if len(segments) >= 2:
        return f"{segments[0]} - {segments[1]}"
    if len(segments) == 1:
        return segments[0]

    fallback = re.sub(r"[\(\[\{][^)\]\}]*[\)\]\}]", " ", raw)
    fallback = re.sub(r"\s+", " ", fallback).strip(" -–—|")
    return fallback or raw


_RETENTION_HOOK_BANK: tuple[str, ...] = (
    "Wait for this part… 🎧",
    "2 AM headphones only 🌙",
    "Turn it up for this drop",
    "Send this to someone special",
)


def generate_hook_from_title(title: str, song: str = "") -> str:
    """Generate a concise <= 6-word opening hook from the cleaned title."""
    base = song.strip() or clean_song_title(title)
    # Prefer the song/main title side before " - "
    head = base.split(" - ", 1)[0].strip() if " - " in base else base
    words = [w.strip(",;|") for w in head.split() if w.strip(",;|-–—")]
    return " ".join(words[:HOOK_MAX_WORDS])


def compute_telegram_video_bitrate_bps(
    duration_s: float,
    target_mb: float = TELEGRAM_TARGET_MB_DEFAULT,
    overhead_fraction: float = 0.06,
) -> int:
    """Compute target video bitrate (bps) for ``reel_telegram.mp4`` under ``target_mb``."""
    target_bytes = max(50_000, int(float(target_mb) * 1024 * 1024))
    usable_bytes = max(25_000, int(target_bytes * (1.0 - max(0.0, min(0.3, overhead_fraction)))))
    dur = max(1.0, float(duration_s))
    bps = int((usable_bytes * 8) / dur)
    return max(50_000, min(bps, 20_000_000))


def encode_telegram_variant(
    src_video: Path,
    dest_video: Path,
    duration_s: float,
    target_mb: float = TELEGRAM_TARGET_MB_DEFAULT,
    use_nvenc: bool | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, int, str]:
    """Encode ``reel_telegram.mp4`` below ``target_mb``, retrying once at -15% bitrate if needed.

    Returns ``(ok, final_size_bytes, skip_reason)``.
    """
    target_bytes = int(float(target_mb) * 1024 * 1024)
    nvenc = detect_nvenc() if use_nvenc is None else use_nvenc
    bitrate_bps = compute_telegram_video_bitrate_bps(duration_s, target_mb=target_mb)

    def _run_encode(bps: int) -> int:
        kbps = max(50, int(round(bps / 1000.0)))
        buf_kbps = max(100, kbps * 2)
        if nvenc:
            codec_args = [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-b:v",
                f"{kbps}k",
                "-maxrate",
                f"{kbps}k",
                "-bufsize",
                f"{buf_kbps}k",
                "-profile:v",
                "high",
            ]
        else:
            codec_args = [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-b:v",
                f"{kbps}k",
                "-maxrate",
                f"{kbps}k",
                "-bufsize",
                f"{buf_kbps}k",
                "-profile:v",
                "high",
            ]
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(src_video.resolve()),
            "-vf",
            f"scale={REEL_WIDTH}:{REEL_HEIGHT}:flags=lanczos,setsar=1",
            "-an",
            *codec_args,
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(REEL_FPS),
            "-g",
            str(REEL_GOP),
            "-movflags",
            "+faststart",
            str(dest_video.resolve()),
        ]
        run_ffmpeg(cmd, total_duration_s=duration_s, cancel_event=cancel_event)
        return dest_video.stat().st_size if dest_video.is_file() else 0

    actual_bytes = _run_encode(bitrate_bps)
    if actual_bytes <= target_bytes:
        return True, actual_bytes, ""

    logger.warning(
        "Telegram variant exceeded %.1f MB (%d > %d bytes); retrying at -15%% bitrate.",
        target_mb,
        actual_bytes,
        target_bytes,
    )
    retry_bps = max(50_000, int(bitrate_bps * 0.85))
    actual_bytes = _run_encode(retry_bps)
    if actual_bytes <= target_bytes:
        return True, actual_bytes, ""

    dest_video.unlink(missing_ok=True)
    reason = (
        f"Telegram video exceeded {target_mb:.0f} MB limit even after 15% bitrate reduction "
        f"({actual_bytes / (1024 * 1024):.1f} MB). Full-quality reel.mp4 is saved locally."
    )
    logger.warning("%s", reason)
    return False, actual_bytes, reason


def _load_default_runtime_settings() -> tuple[dict[str, Any], Path, float, float]:
    """Load optional defaults from ``config/server.json`` without failing if unconfigured."""
    defaults = {
        "duration": 30,
        "hook_text": True,
        "loop": False,
        "subtitles_default": False,
        "backdrop": "blur",
        "grain": GRAIN_DEFAULT,
        "isolate_vocals": False,
        "min_confidence": SUBTITLE_MIN_CONFIDENCE_DEFAULT,
        "sub_style": SUBTITLE_STYLE_DEFAULT,
        "sub_pos": SUBTITLE_POS_DEFAULT,
    }
    ready_dir = READY_TO_POST_ROOT
    tg_target_mb = TELEGRAM_TARGET_MB_DEFAULT
    max_dur_s = DEFAULT_MAX_VIDEO_DURATION_S
    if SERVER_CONFIG_PATH.is_file():
        try:
            from bot.config import load_server_config  # noqa: PLC0415

            scfg = load_server_config(SERVER_CONFIG_PATH)
            defaults = {
                "duration": scfg.one_tap.duration,
                "hook_text": scfg.one_tap.hook_text,
                "loop": scfg.one_tap.loop,
                "subtitles_default": scfg.one_tap.subtitles_default,
                "backdrop": scfg.one_tap.backdrop,
                "grain": scfg.one_tap.grain,
                "isolate_vocals": scfg.subtitles.isolate_vocals,
                "min_confidence": scfg.subtitles.min_confidence,
                "sub_style": scfg.subtitles.default_style,
                "sub_pos": scfg.subtitles.default_pos,
            }
            ready_dir = scfg.resolved_ready_to_post_dir()
            tg_target_mb = scfg.telegram_target_mb
            max_dur_s = scfg.max_video_duration_s
        except Exception as exc:
            logger.debug("Using fallback one-tap defaults (%s)", exc)
    return defaults, ready_dir, tg_target_mb, max_dur_s


def _allocate_unique_folder(ready_root: Path, base_name: str) -> Path:
    ready_root.mkdir(parents=True, exist_ok=True)
    candidate = ready_root / base_name
    if not candidate.exists():
        return candidate
    suffix = 2
    while True:
        alt = ready_root / f"{base_name}_{suffix}"
        if not alt.exists():
            return alt
        suffix += 1


def _atomic_publish_directory(stage_dir: Path, dest_dir: Path) -> Path:
    """Atomically move ``stage_dir`` to ``dest_dir`` with no partial directory visible."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(stage_dir, dest_dir)
        return dest_dir
    except OSError:
        # Cross-device fallback: copy into hidden sibling staging dir then atomic rename
        tmp_sibling = dest_dir.parent / f".staging_{uuid.uuid4().hex[:10]}"
        try:
            shutil.copytree(stage_dir, tmp_sibling)
            os.replace(tmp_sibling, dest_dir)
            return dest_dir
        except Exception:
            shutil.rmtree(tmp_sibling, ignore_errors=True)
            raise


def _parse_start_override(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    return parse_timestamp(str(raw).strip())


def run_one_tap(
    url: str,
    overrides: dict[str, Any] | None = None,
    progress_cb: ProgressStageCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> JobResult:
    """Execute the full one-tap YouTube-to-Reel pipeline and package into ``ready_to_post/``."""
    ov = dict(overrides or {})
    ot_defaults, default_ready_dir, default_tg_mb, default_max_dur = _load_default_runtime_settings()

    job_id = str(ov.get("job_id") or uuid.uuid4().hex[:10])
    dry_run = bool(ov.get("dry_run", False))
    duration_s = float(ov.get("duration", ot_defaults["duration"]))
    duration_s = max(10.0, min(60.0, duration_s))

    backdrop = str(ov.get("backdrop") or ot_defaults["backdrop"]).lower().strip()
    if backdrop not in ("blur", "solid"):
        backdrop = "blur"

    raw_grain = ov.get("grain", ot_defaults["grain"])
    try:
        grain = max(GRAIN_MIN, min(GRAIN_MAX, int(round(float(raw_grain)))))
    except (TypeError, ValueError):
        grain = GRAIN_DEFAULT

    loop_enabled = bool(ov.get("loop", ot_defaults["loop"]))
    lyrics_text = str(ov.get("lyrics_text", ov.get("lyrics", "")) or "")
    precomputed_phrases = ov.get("subtitle_phrases")
    force_subs = bool(ov.get("force_subs", False))
    if "subs" in ov and ov["subs"] is not None:
        subs_requested = bool(ov["subs"])
    elif "subtitles" in ov and ov["subtitles"] is not None:
        subs_requested = bool(ov["subtitles"])
    elif force_subs or lyrics_text.strip() or precomputed_phrases:
        subs_requested = True
    else:
        subs_requested = bool(ot_defaults["subtitles_default"])
    if ov.get("subs") is False or ov.get("subtitles") is False:
        subs_requested = False

    raw_image_paths = ov.get("image_paths") or []
    image_paths: list[Path] = [Path(str(p).strip()) for p in raw_image_paths if str(p).strip()]
    raw_image_path = str(ov.get("image_path") or "").strip()
    if not image_paths and raw_image_path:
        image_paths = [Path(raw_image_path)]
    image_paths = image_paths[:6]
    image_path: Path | None = image_paths[0] if image_paths else None
    quote_text = str(ov.get("quote_text", ov.get("quote", "")) or "").strip()
    if quote_text:
        subs_requested = False
    text_format = str(ov.get("text_format") or "auto").strip().lower()
    raw_fmt = str(ov.get("format_mode") or "reel").strip().lower()
    format_mode = "post" if raw_fmt in ("post", "4:5", "feed") else ("square" if raw_fmt in ("square", "1:1") else "reel")
    fmt_spec = get_format_spec(format_mode)
    out_w = int(fmt_spec["width"])
    out_h = int(fmt_spec["height"])
    sub_style = normalize_subtitle_style(str(ov.get("sub_style") or ot_defaults.get("sub_style", SUBTITLE_STYLE_DEFAULT)))
    default_sub_pos = "float" if image_path is not None else str(ot_defaults.get("sub_pos", SUBTITLE_POS_DEFAULT))
    raw_sub_pos = str(ov.get("sub_pos") or default_sub_pos).lower().strip()
    sub_pos = raw_sub_pos if raw_sub_pos in ("over", "float") else "below"
    try:
        sub_offset = max(-3.0, min(3.0, float(ov.get("sub_offset", 0.0) or 0.0)))
    except (TypeError, ValueError):
        sub_offset = 0.0
    beat_pulse = bool(ov.get("beat", False))
    beat_zoom = bool(ov.get("beat_zoom", False))
    char_zoom = bool(ov.get("char_zoom", False))
    slowmo = bool(ov.get("slowmo", False))
    reverb = bool(ov.get("reverb", False))
    visualizer = bool(ov.get("visualizer", False))
    smart_crop = bool(ov.get("smart_crop", False))
    nocovertext = bool(ov.get("nocovertext", False))
    notitle = bool(ov.get("notitle", False))
    isolate_vocals = bool(ov.get("isolate_vocals", ot_defaults.get("isolate_vocals", False)))
    min_confidence = int(ov.get("min_confidence", ot_defaults.get("min_confidence", SUBTITLE_MIN_CONFIDENCE_DEFAULT)))
    nohook = bool(ov.get("nohook", ov.get("no_hook", False)))
    manual_start_s = _parse_start_override(ov.get("start", ov.get("manual_start_s")))
    option_rank = max(1, int(ov.get("option", 1) or 1))
    ready_root = Path(ov.get("ready_to_post_dir", default_ready_dir))
    telegram_target_mb = float(ov.get("telegram_target_mb", default_tg_mb))
    max_video_duration_s = float(ov.get("max_video_duration_s", default_max_dur))

    base_preset = copy.deepcopy(ov["preset"]) if isinstance(ov.get("preset"), dict) else load_filter_preset()
    if ov.get("look"):
        base_preset = apply_look_variant(base_preset, str(ov["look"]))
    base_preset["backdrop"] = backdrop
    base_preset["grain"] = grain
    base_preset["loop_crossfade"] = loop_enabled
    if smart_crop:
        base_preset["smart_crop"] = True

    def _emit(stage: str, frac: float, msg: str = "") -> None:
        if progress_cb is not None:
            progress_cb(stage, max(0.0, min(1.0, frac)), msg or stage)

    def _chk_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled by user.")

    warnings: list[str] = []
    _chk_cancel()

    # 1. Resolve song name -> YouTube URL if needed, then fetch metadata
    _emit("Reading video info", 0.05, "Reading video info")
    if dry_run:
        metadata = YouTubeMetadata(
            url=url,
            video_id="dryrun",
            title=str(ov.get("song_name") or "DryRun Video - Artist"),
            channel="CLI",
            duration_s=240.0,
            max_height=1080,
        )
    else:
        if not url.lower().startswith(("http://", "https://")):
            hits = search_youtube_songs(url, max_results=1, cancel_event=cancel_event)
            if not hits:
                raise RuntimeError(f"No YouTube results found for song query: {url!r}")
            url = str(hits[0]["url"])
        metadata = extract_youtube_info(
            url,
            cancel_event=cancel_event,
            max_duration_s=max_video_duration_s,
        )

    song = str(ov.get("song_name") or "").strip() or clean_song_title(metadata.title, metadata.channel)

    # 3. Hook text resolution
    hook_override = ov.get("hook_text", ov.get("hook"))
    if nohook or hook_override is False:
        hook_text = ""
        base_preset["hook_enabled"] = False
    elif isinstance(hook_override, str) and hook_override.strip():
        raw_h = hook_override.strip()
        if raw_h.lower() in ("auto", "bait"):
            idx = sum(ord(ch) for ch in (song or metadata.title)) % len(_RETENTION_HOOK_BANK)
            hook_text = _RETENTION_HOOK_BANK[idx]
        else:
            hook_text = " ".join(raw_h.split()[:HOOK_MAX_WORDS])
        base_preset["hook_enabled"] = True
    elif ot_defaults["hook_text"] or ("nohook" in ov and not nohook):
        hook_text = generate_hook_from_title(metadata.title, song)
        base_preset["hook_enabled"] = bool(hook_text)
    else:
        hook_text = ""
        base_preset["hook_enabled"] = False

    encoder_used = "h264_nvenc" if detect_nvenc() else "libx264"

    with job_temp_dir(f"ot_{job_id[:8]}") as job_dir:
        _chk_cancel()
        dur_label = int(round(duration_s))
        _emit(f"Finding best {dur_label}s", 0.15, f"Finding best {dur_label}s")

        # 2. Candidate windows (or reuse passed candidates / manual start)
        passed_cands = ov.get("candidates")
        if manual_start_s is not None:
            candidates = find_candidate_windows(
                metadata=metadata,
                duration_s=duration_s,
                job_dir=job_dir,
                manual_start_s=manual_start_s,
                cancel_event=cancel_event,
            )
            option_index = 1
        elif passed_cands:
            candidates = [
                c if isinstance(c, WindowCandidate) else WindowCandidate.from_dict(c)
                for c in passed_cands
            ]
            option_index = ((option_rank - 1) % len(candidates)) + 1
        elif dry_run:
            candidates = [
                WindowCandidate(60.0, 60.0 + duration_s, 0.95, "Heatmap + Audio", rank=1, confidence=0.95)
            ]
            option_index = 1
        else:
            candidates = find_candidate_windows(
                metadata=metadata,
                duration_s=duration_s,
                job_dir=job_dir,
                top_k=5,
                cancel_event=cancel_event,
            )
            option_index = ((option_rank - 1) % len(candidates)) + 1

        chosen = candidates[option_index - 1]
        pad = 1.5
        dl_start = max(0.0, chosen.start_s - pad)
        dl_end = min(metadata.duration_s or (chosen.end_s + pad), chosen.end_s + pad)
        trim_offset = chosen.start_s - dl_start
        actual_dur = max(1.0, chosen.end_s - chosen.start_s)

        ass_rel: str | None = None
        sub_prep = SubtitlePrepResult(
            enabled=False,
            mode="off",
            source="off",
            status_line="off",
            style=sub_style,
            subpos=sub_pos,
            offset_s=sub_offset,
        )
        caption_lang = ""

        if dry_run:
            if subs_requested:
                ass_rel = "subtitles.ass"
                sub_prep = SubtitlePrepResult(
                    enabled=True,
                    mode="lyrics" if lyrics_text.strip() else "auto",
                    source="lyrics_pasted" if lyrics_text.strip() else "whisper",
                    status_line=f"on (audio transcription, confidence 85%, style {sub_style})",
                    confidence=85,
                    language=metadata.language or "te",
                    style=sub_style,
                    subpos=sub_pos,
                    offset_s=sub_offset,
                )
            spec = build_filter_graph(
                base_preset,
                mode="youtube",
                options={
                    "src_width": 1920,
                    "src_height": max(MIN_SOURCE_HEIGHT, metadata.max_height or 1080),
                    "duration_s": actual_dur,
                    "pre_filter": f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS",
                    "hook_text": hook_text,
                    "ass_filename": ass_rel,
                    "top_title_in_ass": bool(sub_prep.enabled and not notitle),
                    "loop_crossfade": loop_enabled,
                    "beat_zoom": beat_zoom,
                    "beat_times_s": [1.0, 2.0, 3.0] if beat_zoom else [],
                    "visualizer": visualizer,
                    "viz_audio_label": "0:a" if visualizer else "",
                    "fade_in_s": VIDEO_FADE_IN_S,
                    "fade_out_s": VIDEO_FADE_OUT_S,
                },
            )
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-y",
                "-i",
                "hq_range.mp4",
                *[a for sub in spec.extra_inputs for a in sub],
                "-filter_complex",
                spec.filter_complex,
                "-map",
                spec.output_label,
                "-an",
                *get_video_encoder_args(),
                "reel.mp4",
            ]
            run_ffmpeg(cmd, cwd=job_dir, total_duration_s=actual_dur, dry_run=True)
            cap_bundle = build_one_tap_caption_bundle(
                title=metadata.title,
                song_artist=song,
                url=url,
                start_s=chosen.start_s,
                end_s=chosen.end_s,
                source=chosen.source,
                video_duration_s=metadata.duration_s,
                hook_text=hook_text,
            )
            return JobResult(
                job_id=job_id,
                folder_path=None,
                reel_path=ready_root / "dry_run" / "reel.mp4",
                telegram_reel_path=ready_root / "dry_run" / "reel_telegram.mp4",
                cover_path=ready_root / "dry_run" / "cover.jpg",
                caption_path=ready_root / "dry_run" / "caption.txt",
                info_path=ready_root / "dry_run" / "info.json",
                title=metadata.title,
                url=url,
                song=song,
                hook_text=hook_text,
                chosen_window=chosen,
                candidates=candidates,
                option_index=option_index,
                source_duration_s=metadata.duration_s,
                clip_duration_s=round(actual_dur, 2),
                encoder_used=encoder_used,
                short_caption=cap_bundle.short_caption,
                poetic_caption=cap_bundle.poetic_caption,
                cta_caption=cap_bundle.cta_caption,
                hashtags=cap_bundle.hashtags,
                hashtags_line=cap_bundle.hashtags_line,
                subtitles_requested=subs_requested,
                subtitles_enabled=sub_prep.enabled,
                subtitles_status=sub_prep.status_line,
                caption_source=sub_prep.source,
                caption_lang=sub_prep.language,
                subtitle_mode=sub_prep.mode,
                subtitle_confidence=sub_prep.confidence,
                subtitle_style=sub_prep.style,
                subtitle_pos=sub_prep.subpos,
                subtitle_offset_s=sub_prep.offset_s,
                warnings=warnings,
                dry_run=True,
                ffmpeg_command=format_command_for_display(cmd),
                filter_graph=spec.filter_complex,
            )

        # Download HQ range OR prepare uploaded photo for Ken Burns motion
        _chk_cancel()
        if image_path is not None:
            from core.silent_builder import prepare_2x_portrait_image

            for img_p in image_paths:
                if not img_p.is_file():
                    raise FileNotFoundError(f"Uploaded image not found: {img_p}")
            _emit("Preparing photo canvas", 0.30, "Preparing photo canvas")
            for idx, img_p in enumerate(image_paths):
                dest_png = job_dir / f"bg_2x_{idx}.png"
                prepare_2x_portrait_image(img_p, dest_png, target_width=out_w, target_height=out_h)
            hq_file = job_dir / "bg_2x_0.png"
            hq_info = MediaInfo(
                path=hq_file,
                width=out_w * 2,
                height=out_h * 2,
                duration=actual_dur,
                fps=float(REEL_FPS),
                has_audio=False,
            )
        else:
            _emit("Downloading 1080p", 0.30, "Downloading 1080p")
            hq_file, actual_h, low_res = download_hq_range(
                url, dl_start, dl_end, job_dir / "hq_range", cancel_event=cancel_event
            )
            if low_res:
                warnings.append(
                    f"Source resolution was {actual_h}p (<1080p); used best available stream."
                )
            hq_info = probe_media(hq_file)

        # Optional audio-driven subtitles & beat/visualizer/cinema prep
        beat_times: list[float] = []
        audio_source_for_viz: Path | None = hq_file if hq_info.has_audio else None
        if (beat_zoom or visualizer or slowmo or reverb or len(image_paths) > 1) and audio_source_for_viz is None:
            try:
                audio_source_for_viz = download_audio_for_analysis(
                    url,
                    job_dir,
                    start_s=dl_start,
                    end_s=dl_end,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                logger.debug("Audio prep for zoom/viz/fx skipped (%s)", exc)

        if (beat_zoom or slowmo or len(image_paths) > 1) and audio_source_for_viz is not None:
            try:
                samples, sr = decode_audio_mono_16k(audio_source_for_viz, start_s=trim_offset, duration_s=actual_dur)
                beat_times = [float(b) for b in detect_beats_in_window(samples, sr=sr)]
            except Exception as exc:
                logger.debug("Beat detection for zoom/slowmo skipped (%s)", exc)

        if subs_requested:
            _chk_cancel()
            _emit("Transcribing & styling subtitles", 0.38, "Transcribing & styling subtitles")
            audio_source = audio_source_for_viz if audio_source_for_viz is not None else hq_file
            if not hq_info.has_audio and audio_source_for_viz is None and not precomputed_phrases:
                audio_source = download_audio_for_analysis(
                    url,
                    job_dir,
                    start_s=dl_start,
                    end_s=dl_end,
                    cancel_event=cancel_event,
                )
                audio_source_for_viz = audio_source

            if beat_pulse and not beat_times:
                try:
                    beat_src = audio_source if probe_media(audio_source).has_audio else hq_file
                    samples, sr = decode_audio_mono_16k(beat_src, start_s=trim_offset, duration_s=actual_dur)
                    beat_times = [float(b) for b in detect_beats_in_window(samples, sr=sr)]
                except Exception as exc:
                    logger.debug("Beat detection for subtitle pulse skipped (%s)", exc)

            if precomputed_phrases:
                blocks_edit = [
                    b if isinstance(b, LyricBlock) else LyricBlock.from_dict(b)
                    for b in precomputed_phrases
                ]
                if abs(sub_offset) > 1e-6:
                    blocks_edit = shift_lyric_timings(blocks_edit, sub_offset)
                ass_dest = job_dir / "subtitles.ass"
                generate_ass_file(
                    blocks_edit,
                    ass_dest,
                    style=sub_style,  # type: ignore[arg-type]
                    subpos=sub_pos,
                    song_title=song,
                    notitle=notitle,
                    beat_pulse=beat_pulse,
                    beat_times_s=beat_times,
                    backdrop=backdrop,
                    format_mode=format_mode,
                )
                ass_rel = "subtitles.ass"
                sub_prep = SubtitlePrepResult(
                    enabled=True,
                    mode="lyrics",
                    source="edited_table",
                    status_line=f"on (your lyrics, aligned to the audio, style {sub_style})",
                    confidence=100,
                    language=metadata.language or "",
                    style=sub_style,
                    subpos=sub_pos,
                    offset_s=sub_offset,
                    blocks=blocks_edit,
                    ass_path=ass_dest,
                )
            else:
                sub_prep = prepare_clip_subtitles(
                    job_dir=job_dir,
                    source_media=audio_source,
                    url=url,
                    song=song,
                    clip_start_s=chosen.start_s,
                    clip_duration_s=actual_dur,
                    source_trim_offset_s=trim_offset,
                    style=sub_style,
                    subpos=sub_pos,
                    offset_s=sub_offset,
                    force_subs=force_subs,
                    min_confidence=min_confidence,
                    isolate_vocals=isolate_vocals,
                    lyrics_text=lyrics_text,
                    beat_pulse=beat_pulse,
                    beat_times_s=beat_times,
                    notitle=notitle,
                    backdrop=backdrop,
                    metadata_language=metadata.language,
                    subtitles_dict=metadata.subtitles,
                    automatic_captions_dict=metadata.automatic_captions,
                    cancel_event=cancel_event,
                    format_mode=format_mode,
                    text_format=text_format,
                    source_duration_s=metadata.duration_s,
                )
                if sub_prep.enabled and sub_prep.ass_path is not None:
                    ass_rel = sub_prep.ass_path.name
                warnings.extend(sub_prep.warnings)
            caption_lang = sub_prep.language

        subtitles_enabled = sub_prep.enabled
        subtitles_status = sub_prep.status_line
        caption_source = sub_prep.source

        # Render full quality reel.mp4
        _chk_cancel()
        _emit("Rendering 0%", 0.45, "Rendering 0%")
        stage_dir = job_dir / "package"
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_reel = stage_dir / "reel.mp4"

        extra_viz_audio_args: list[str] = []
        viz_audio_label = ""
        reverb_audio_label = ""
        next_input_idx = 1
        need_extra_audio = False
        if visualizer or reverb:
            if hq_info.has_audio:
                viz_audio_label = "0:a"
                reverb_audio_label = "0:a"
            elif audio_source_for_viz is not None and probe_media(audio_source_for_viz).has_audio:
                extra_viz_audio_args = [
                    "-ss",
                    f"{trim_offset:.3f}",
                    "-t",
                    f"{actual_dur:.3f}",
                    "-i",
                    audio_source_for_viz.name,
                ]
                viz_audio_label = "1:a"
                reverb_audio_label = "1:a"
                next_input_idx = 2
                need_extra_audio = True

        # Optional Cinema FX (only runs when explicitly toggled ON)
        render_dur = actual_dur
        char_center = (0.5, 0.42)
        slowmo_win: tuple[float, float, float] | None = None
        if char_zoom and image_path is None:
            from core.cinema_fx import detect_subject_center

            char_center = detect_subject_center(hq_file)

        if slowmo and image_path is None:
            from core.cinema_fx import build_slowmo_pre_filter, pick_slowmo_window, remap_blocks_for_slowmo

            slowmo_win = pick_slowmo_window(actual_dur, beat_times_s=beat_times)
            if slowmo_win is not None:
                s0, s1, factor = slowmo_win
                pre_filter, render_dur = build_slowmo_pre_filter(trim_offset, actual_dur, s0, s1, factor=factor)
                if subtitles_enabled and ass_rel and sub_prep.blocks:
                    warped_blocks = remap_blocks_for_slowmo(list(sub_prep.blocks), s0, s1, factor)
                    generate_ass_file(
                        warped_blocks,
                        job_dir / ass_rel,
                        style=sub_style,  # type: ignore[arg-type]
                        subpos=sub_pos,
                        song_title=song,
                        notitle=notitle,
                        beat_pulse=beat_pulse,
                        beat_times_s=beat_times,
                        backdrop=backdrop,
                        format_mode=format_mode,
                    )
            else:
                pre_filter = f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS"
            render_mode = "youtube"
            main_input_args = ["-i", hq_file.name]
        elif len(image_paths) > 1:
            slideshow_path = _build_beat_slideshow_video(
                job_dir=job_dir,
                image_count=len(image_paths),
                duration_s=actual_dur,
                out_w=out_w,
                out_h=out_h,
                beat_times_s=beat_times,
                cancel_event=cancel_event,
            )
            pre_filter = "null"
            render_mode = "portrait"
            main_input_args = ["-i", slideshow_path.name]
        elif image_path is not None:
            frames = max(30, int(round(actual_dur * REEL_FPS)))
            pan_expr = f"iw/2-(iw/zoom/2)+(iw*0.012*(1-cos(PI*on/{frames}))/2)"
            pre_filter = (
                f"zoompan=z='min(zoom+0.0006,1.12)':"
                f"x='{pan_expr}':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={out_w}x{out_h}:fps={REEL_FPS}"
            )
            render_mode = "portrait"
            main_input_args = ["-i", hq_file.name]
        else:
            pre_filter = f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS"
            render_mode = "youtube"
            main_input_args = ["-i", hq_file.name]

        kinetic_layers: list[Any] = []
        if quote_text:
            from core.text_render import render_kinetic_text_layers

            kinetic_layers = render_kinetic_text_layers(
                job_dir=job_dir,
                quote=quote_text,
                author="",
                style="Serif Elegant",
                position="center",
                duration_s=render_dur,
            )

        spec = build_filter_graph(
            base_preset,
            mode=render_mode,
            options={
                "job_dir": job_dir,
                "next_input_index": next_input_idx,
                "src_width": hq_info.width or 1920,
                "src_height": hq_info.height or 1080,
                "duration_s": render_dur,
                "pre_filter": pre_filter,
                "kinetic_layers": kinetic_layers,
                "hook_text": hook_text,
                "ass_filename": ass_rel,
                "top_title_in_ass": bool(subtitles_enabled and not notitle),
                "loop_crossfade": loop_enabled,
                "format_mode": format_mode,
                "beat_zoom": beat_zoom,
                "beat_times_s": beat_times,
                "char_zoom": char_zoom,
                "char_center": char_center,
                "visualizer": bool(visualizer and viz_audio_label),
                "viz_audio_label": viz_audio_label,
                "fade_in_s": VIDEO_FADE_IN_S,
                "fade_out_s": VIDEO_FADE_OUT_S,
                "emit_nosubs": bool(subtitles_enabled and ass_rel and not dry_run),
            },
        )
        filter_complex = spec.filter_complex
        audio_output_args: list[str] = ["-an"]
        if reverb and reverb_audio_label:
            from core.cinema_fx import build_reverb_audio_filter

            a_trim_start = 0.0 if need_extra_audio else trim_offset
            a_chain = build_reverb_audio_filter(
                trim_offset=a_trim_start,
                duration_s=actual_dur,
                out_duration_s=render_dur if slowmo_win is not None else None,
            )
            filter_complex = f"{filter_complex};[{reverb_audio_label}]{a_chain}[a_reverb]"
            audio_output_args = ["-map", "[a_reverb]", "-c:a", "aac", "-b:a", "192k"]

        nosubs_cache_args: list[str] = []
        nosubs_cache_file: Path | None = None
        if spec.nosubs_label and not dry_run:
            FIXSUBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            nosubs_cache_file = FIXSUBS_CACHE_DIR / f"{job_id}.mp4"
            nosubs_cache_args = [
                "-map",
                spec.nosubs_label,
                "-an",
                *get_video_encoder_args(),
                str(nosubs_cache_file),
            ]

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            *main_input_args,
            *extra_viz_audio_args,
            *[a for sub in spec.extra_inputs for a in sub],
            "-filter_complex",
            filter_complex,
            "-map",
            spec.output_label,
            *audio_output_args,
            *get_video_encoder_args(),
            str(stage_reel),
            *nosubs_cache_args,
        ]
        run_ffmpeg(
            cmd,
            cwd=job_dir,
            total_duration_s=render_dur,
            progress_cb=lambda f, _m: _emit(
                f"Rendering {int(round(f * 100))}%",
                0.45 + f * 0.35,
                f"Rendering {int(round(f * 100))}%",
            ),
            cancel_event=cancel_event,
        )
        if nosubs_cache_file is not None and nosubs_cache_file.is_file():
            try:
                cached_files = sorted(
                    FIXSUBS_CACHE_DIR.glob("*.mp4"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for old_cache in cached_files[3:]:
                    old_cache.unlink(missing_ok=True)
            except Exception:
                pass

        # Packaging: Telegram variant + cover + caption + info.json
        _chk_cancel()
        _emit("Packaging", 0.84, "Packaging")

        stage_tg = stage_dir / "reel_telegram.mp4"
        tg_ok, tg_bytes, tg_skip_reason = encode_telegram_variant(
            stage_reel,
            stage_tg,
            duration_s=actual_dur,
            target_mb=telegram_target_mb,
            cancel_event=cancel_event,
        )
        if not tg_ok and tg_skip_reason:
            warnings.append(tg_skip_reason)

        stage_cover = stage_dir / "cover.jpg"
        extract_best_cover_frame(stage_reel, stage_cover, min_time_s=1.0)
        if not nocovertext:
            render_editorial_cover(
                stage_cover,
                song_title=song,
                watermark_text=str(base_preset.get("watermark_text", WATERMARK_TEXT_DEFAULT) or WATERMARK_TEXT_DEFAULT),
            )

        cap_bundle = build_one_tap_caption_bundle(
            title=metadata.title,
            song_artist=song,
            url=url,
            start_s=chosen.start_s,
            end_s=chosen.end_s,
            source=chosen.source,
            video_duration_s=metadata.duration_s,
            hook_text=hook_text,
        )
        stage_caption = stage_dir / "caption.txt"
        stage_caption.write_text(cap_bundle.full_text, encoding="utf-8")

        has_staged_ass = False
        has_staged_sub_json = False
        has_staged_sub_txt = False
        if subtitles_enabled and ass_rel and (job_dir / ass_rel).is_file():
            shutil.copy2(job_dir / ass_rel, stage_dir / "subtitles.ass")
            has_staged_ass = True
            (stage_dir / "subtitles.json").write_text(
                json.dumps(sub_prep.to_json_payload(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            has_staged_sub_json = True
            (stage_dir / "subtitles.txt").write_text(sub_prep.to_plain_text(), encoding="utf-8")
            has_staged_sub_txt = True

        reel_bytes = stage_reel.stat().st_size
        cover_bytes = stage_cover.stat().st_size
        force_hours = metadata.duration_s > 3600.0
        info_payload = {
            "job_id": job_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "format_mode": format_mode,
            "title": metadata.title,
            "channel": metadata.channel,
            "url": url,
            "song": song,
            "hook_text": hook_text,
            "chosen_window": {
                **chosen.to_dict(),
                "start_formatted": format_clip_clock(chosen.start_s, force_hours=force_hours),
                "end_formatted": format_clip_clock(chosen.end_s, force_hours=force_hours),
            },
            "option_index": option_index,
            "candidates": [
                {
                    **c.to_dict(),
                    "start_formatted": format_clip_clock(c.start_s, force_hours=force_hours),
                    "end_formatted": format_clip_clock(c.end_s, force_hours=force_hours),
                }
                for c in candidates
            ],
            "subtitles": {
                "requested": subs_requested,
                "enabled": subtitles_enabled,
                "status": subtitles_status,
                "mode": sub_prep.mode,
                "source": caption_source,
                "confidence": int(sub_prep.confidence),
                "language": caption_lang,
                "style": sub_prep.style,
                "subpos": sub_prep.subpos,
                "offset": round(sub_prep.offset_s, 3),
                "from_cache": sub_prep.from_cache,
            },
            "preset": {
                "active_look": base_preset.get("active_look", "Meherr Dark (Default)"),
                "backdrop": backdrop,
                "grain": grain,
                "loop_crossfade": loop_enabled,
                "hook_enabled": base_preset.get("hook_enabled", True),
            },
            "overrides": {
                k: (str(v) if isinstance(v, Path) else v)
                for k, v in ov.items()
                if k not in ("preset", "candidates", "subtitle_phrases")
            },
            "encoder_used": encoder_used,
            "durations": {
                "source_s": round(metadata.duration_s, 2),
                "clip_s": round(actual_dur, 2),
            },
            "file_sizes": {
                "reel_bytes": reel_bytes,
                "reel_mb": round(reel_bytes / (1024 * 1024), 2),
                "reel_telegram_bytes": tg_bytes if tg_ok else 0,
                "reel_telegram_mb": round(tg_bytes / (1024 * 1024), 2) if tg_ok else 0.0,
                "cover_bytes": cover_bytes,
            },
            "warnings": warnings,
        }
        stage_info = stage_dir / "info.json"
        stage_info.write_text(json.dumps(info_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        _chk_cancel()
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        sanitized_title = sanitize_filename(song or metadata.title, max_length=60)
        dest_dir = _allocate_unique_folder(ready_root, f"{stamp}_{sanitized_title}")
        final_dir = _atomic_publish_directory(stage_dir, dest_dir)

    final_reel = final_dir / "reel.mp4"
    final_tg: Path | None = (final_dir / "reel_telegram.mp4") if tg_ok else None
    final_cover = final_dir / "cover.jpg"
    final_caption = final_dir / "caption.txt"
    final_info = final_dir / "info.json"
    final_ass: Path | None = (final_dir / "subtitles.ass") if has_staged_ass else None
    final_sub_json: Path | None = (final_dir / "subtitles.json") if has_staged_sub_json else None
    final_sub_txt: Path | None = (final_dir / "subtitles.txt") if has_staged_sub_txt else None

    record_history_entry(
        {
            "kind": "one_tap",
            "title": metadata.title,
            "song": song,
            "video_path": str(final_reel),
            "cover_path": str(final_cover),
            "caption_path": str(final_caption),
            "duration_s": round(actual_dur, 2),
            "look": base_preset.get("active_look", "Meherr Dark (Default)"),
        }
    )

    _emit("Sending", 0.95, "Ready to send")
    return JobResult(
        job_id=job_id,
        folder_path=final_dir,
        reel_path=final_reel,
        telegram_reel_path=final_tg,
        cover_path=final_cover,
        caption_path=final_caption,
        info_path=final_info,
        title=metadata.title,
        url=url,
        song=song,
        hook_text=hook_text,
        chosen_window=chosen,
        candidates=candidates,
        option_index=option_index,
        source_duration_s=metadata.duration_s,
        clip_duration_s=round(actual_dur, 2),
        encoder_used=encoder_used,
        reel_size_bytes=reel_bytes,
        telegram_size_bytes=tg_bytes if tg_ok else 0,
        telegram_skip_reason=tg_skip_reason,
        short_caption=cap_bundle.short_caption,
        poetic_caption=cap_bundle.poetic_caption,
        cta_caption=cap_bundle.cta_caption,
        hashtags=cap_bundle.hashtags,
        hashtags_line=cap_bundle.hashtags_line,
        subtitles_requested=subs_requested,
        subtitles_enabled=subtitles_enabled,
        subtitles_status=subtitles_status,
        caption_source=caption_source,
        caption_lang=caption_lang,
        subtitles_ass_path=final_ass,
        subtitles_json_path=final_sub_json,
        subtitles_txt_path=final_sub_txt,
        subtitle_mode=sub_prep.mode,
        subtitle_confidence=sub_prep.confidence,
        subtitle_style=sub_prep.style,
        subtitle_pos=sub_prep.subpos,
        subtitle_offset_s=sub_prep.offset_s,
        subtitle_phrases=[b.to_dict() for b in sub_prep.blocks],
        format_mode=format_mode,
        warnings=warnings,
        dry_run=False,
        ffmpeg_command=format_command_for_display(cmd),
        filter_graph=spec.filter_complex,
    )


def _compute_beat_slideshow_cuts(
    image_count: int,
    duration_s: float,
    beat_times_s: Sequence[float] | None = None,
    min_seg_s: float = 2.0,
) -> list[float]:
    """Compute N-1 transition timestamps snapped to nearest detected beats."""
    n = max(2, int(image_count))
    total = max(float(n) * min_seg_s, float(duration_s))
    beats = sorted(float(b) for b in (beat_times_s or []) if 0.5 < float(b) < total - 0.5)
    cuts: list[float] = []
    for i in range(1, n):
        ideal = total * (i / n)
        snapped = ideal
        if beats:
            nearest = min(beats, key=lambda b: abs(b - ideal))
            if abs(nearest - ideal) <= 1.2:
                snapped = nearest
        prev_cut = cuts[-1] if cuts else 0.0
        min_allowed = prev_cut + min_seg_s
        max_allowed = total - (n - i) * min_seg_s
        cuts.append(round(max(min_allowed, min(max_allowed, snapped)), 3))
    return cuts


def _build_beat_slideshow_video(
    *,
    job_dir: Path,
    image_count: int,
    duration_s: float,
    out_w: int,
    out_h: int,
    beat_times_s: Sequence[float] | None = None,
    fade_d: float = 0.45,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Render N prepared 2x images into a beat-synced crossfaded base video."""
    cuts = _compute_beat_slideshow_cuts(image_count, duration_s, beat_times_s=beat_times_s)
    seg_durs: list[float] = []
    for i in range(image_count):
        if i == 0:
            seg_durs.append(cuts[0] + fade_d)
        elif i < image_count - 1:
            seg_durs.append((cuts[i] - cuts[i - 1]) + fade_d)
        else:
            seg_durs.append(max(1.5, duration_s - cuts[-1]))

    inputs: list[str] = []
    chains: list[str] = []
    for i in range(image_count):
        inputs.extend(["-i", f"bg_2x_{i}.png"])
        frames = max(30, int(round(seg_durs[i] * REEL_FPS)))
        if i % 2 == 0:
            pan_expr = f"iw/2-(iw/zoom/2)+(iw*0.012*(1-cos(PI*on/{frames}))/2)"
            z_expr = "min(zoom+0.0007,1.12)"
        else:
            pan_expr = f"iw/2-(iw/zoom/2)-(iw*0.012*(1-cos(PI*on/{frames}))/2)"
            z_expr = "min(zoom+0.0006,1.10)"
        chains.append(
            f"[{i}:v]zoompan=z='{z_expr}':x='{pan_expr}':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={out_w}x{out_h}:fps={REEL_FPS},format=yuv420p,settb=AVTB[s{i}]"
        )

    cur = "s0"
    for i in range(1, image_count):
        out_lbl = f"x{i}" if i < image_count - 1 else "v_slide"
        chains.append(
            f"[{cur}][s{i}]xfade=transition=fade:duration={fade_d:.3f}:offset={cuts[i - 1]:.3f}[{out_lbl}]"
        )
        cur = out_lbl

    dest = job_dir / "slideshow_base.mp4"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(chains),
        "-map",
        f"[{cur}]",
        "-an",
        *get_video_encoder_args(),
        str(dest),
    ]
    run_ffmpeg(cmd, cwd=job_dir, total_duration_s=duration_s, cancel_event=cancel_event)
    return dest


def _map_new_lyrics_to_timings(
    new_lines: list[LyricBlock],
    existing_blocks: list[LyricBlock],
    clip_duration_s: float,
) -> list[LyricBlock]:
    """Map user-corrected lyric lines onto existing block timestamps (1-to-1 or proportional)."""
    if not new_lines:
        return list(existing_blocks)
    if not existing_blocks:
        return list(new_lines)
    if len(new_lines) == len(existing_blocks):
        return [
            LyricBlock(
                index=idx,
                telugu=nb.telugu,
                english=nb.english,
                start_s=eb.start_s,
                end_s=eb.end_s,
                words=[],
                confidence=1.0,
            )
            for idx, (nb, eb) in enumerate(zip(new_lines, existing_blocks))
        ]
    span_start = max(0.0, float(existing_blocks[0].start_s))
    span_end = min(clip_duration_s, max(span_start + 1.0, float(existing_blocks[-1].end_s)))
    step = (span_end - span_start) / len(new_lines)
    return [
        LyricBlock(
            index=idx,
            telugu=nb.telugu,
            english=nb.english,
            start_s=round(span_start + idx * step, 3),
            end_s=round(min(clip_duration_s, span_start + (idx + 1) * step - 0.04), 3),
            words=[],
            confidence=1.0,
        )
        for idx, nb in enumerate(new_lines)
    ]


def reburn_subtitles_fast(
    folder_dir: Path,
    new_lyrics_text: str = "",
    *,
    style: str | None = None,
    subpos: str | None = None,
    offset_s: float | None = None,
    telegram_target_mb: float | None = None,
    progress_cb: Callable[[str, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> JobResult:
    """Re-burn corrected subtitles onto an existing reel in ~3-5s using cached pre-ASS video."""
    folder = Path(folder_dir)
    info_path = folder / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing info.json in {folder}")
    info_data = json.loads(info_path.read_text(encoding="utf-8"))

    job_id = str(info_data.get("job_id") or "")
    song = str(info_data.get("song") or info_data.get("title") or "")
    url = str(info_data.get("url") or "")
    format_mode = str(info_data.get("format_mode") or "reel")
    chosen_d = info_data.get("chosen_window") or {}
    clip_start_s = float(chosen_d.get("start_s", 0.0))
    clip_end_s = float(chosen_d.get("end_s", 30.0))
    clip_dur = float((info_data.get("durations") or {}).get("clip_s", max(5.0, clip_end_s - clip_start_s)))
    sub_meta = info_data.get("subtitles") or {}
    preset_meta = info_data.get("preset") or {}
    saved_ov = dict(info_data.get("overrides") or {})

    active_style = normalize_subtitle_style(style or str(sub_meta.get("style") or SUBTITLE_STYLE_DEFAULT))
    active_pos = str(subpos or sub_meta.get("subpos") or SUBTITLE_POS_DEFAULT).lower().strip()
    if active_pos not in ("below", "over", "float"):
        active_pos = SUBTITLE_POS_DEFAULT
    active_offset = float(offset_s) if offset_s is not None else float(sub_meta.get("offset", 0.0))
    notitle = bool(saved_ov.get("notitle", False))
    beat_pulse = bool(saved_ov.get("beat", saved_ov.get("beat_pulse", False)))
    backdrop = str(preset_meta.get("backdrop", "blur"))

    nosubs_file = FIXSUBS_CACHE_DIR / f"{job_id}.mp4" if job_id else None
    if nosubs_file is None or not nosubs_file.is_file():
        # Clean fallback to full render when pre-ASS cache was evicted
        fallback_ov = dict(saved_ov)
        fallback_ov["subs"] = True
        fallback_ov["sub_style"] = active_style
        fallback_ov["sub_pos"] = active_pos
        fallback_ov["sub_offset"] = active_offset
        fallback_ov["start"] = clip_start_s
        fallback_ov["duration"] = int(round(clip_dur))
        if new_lyrics_text.strip():
            fallback_ov["lyrics_text"] = new_lyrics_text.strip()
        return run_one_tap(
            url,
            overrides=fallback_ov,
            telegram_target_mb=telegram_target_mb,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    def _emit(stage: str, frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, max(0.0, min(1.0, frac)), msg)

    _emit("Updating subtitles", 0.25, "Updating subtitles")
    sub_json_path = folder / "subtitles.json"
    existing_blocks: list[LyricBlock] = []
    if sub_json_path.is_file():
        try:
            payload = json.loads(sub_json_path.read_text(encoding="utf-8"))
            existing_blocks = [LyricBlock.from_dict(b) for b in (payload.get("blocks") or [])]
        except Exception:
            existing_blocks = []

    if new_lyrics_text.strip():
        parsed_new = parse_lyric_blocks(new_lyrics_text.strip(), default_duration_s=clip_dur)
        blocks = _map_new_lyrics_to_timings(parsed_new, existing_blocks, clip_dur)
        if song:
            save_lyrics_cache(song, clip_start_s, clip_dur, blocks)
    else:
        blocks = existing_blocks

    if not blocks:
        raise ValueError("No subtitle blocks found to re-burn. Include corrected lyrics after /fixsubs.")

    if offset_s is not None and abs(offset_s) > 1e-6:
        blocks = shift_lyric_timings(blocks, float(offset_s))

    reel_path = folder / "reel.mp4"
    tg_path = folder / "reel_telegram.mp4"
    ass_path = folder / "subtitles.ass"

    with job_temp_dir("fixsubs") as job_dir:
        from core.subtitle_style import stage_subtitle_fonts

        stage_subtitle_fonts(job_dir)
        local_ass = job_dir / "subtitles.ass"
        generate_ass_file(
            blocks,
            local_ass,
            style=active_style,  # type: ignore[arg-type]
            subpos=active_pos,
            song_title=song,
            notitle=notitle,
            beat_pulse=beat_pulse,
            backdrop=backdrop,
            format_mode=format_mode,
        )
        shutil.copy2(local_ass, ass_path)

        fmt_spec = get_format_spec(format_mode)
        out_h = int(fmt_spec["height"])
        wm_enabled = bool(saved_ov.get("watermark_enabled", True))
        wm_text = WATERMARK_TEXT_DEFAULT
        wm_y = int(fmt_spec["watermark_y_full"])
        center_x = int(fmt_spec["center_x"])

        vf_parts = ["ass=filename=subtitles.ass:fontsdir=fonts"]
        if wm_enabled and wm_text:
            from core.ffmpeg_utils import escape_drawtext, resolve_font_path
            from config.constants import WATERMARK_ALPHA_DEFAULT, WATERMARK_FONT_ORDER

            fp = resolve_font_path(WATERMARK_FONT_ORDER)
            font_opt = f"fontfile='{fp.as_posix().replace(':', chr(92) + ':')}':" if fp else ""
            esc_wm = escape_drawtext(wm_text)
            vf_parts.append(
                f"drawtext={font_opt}text='{esc_wm}':fontsize=26:fontcolor=white@{WATERMARK_ALPHA_DEFAULT:.2f}:"
                f"shadowcolor=black@0.45:shadowx=0:shadowy=2:x={center_x}-tw/2:y={wm_y}"
            )
        if clip_dur > VIDEO_FADE_IN_S:
            vf_parts.append(f"fade=t=in:st=0:d={VIDEO_FADE_IN_S:.3f}")
        if clip_dur > VIDEO_FADE_OUT_S + 0.2:
            vf_parts.append(f"fade=t=out:st={max(0.0, clip_dur - VIDEO_FADE_OUT_S):.3f}:d={VIDEO_FADE_OUT_S:.3f}")
        vf_parts.append("format=yuv420p")

        stage_reel = job_dir / "reel_fixed.mp4"
        _emit("Re-burning subtitles", 0.5, "Re-burning subtitles")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(nosubs_file.resolve()),
            "-vf",
            ",".join(vf_parts),
            "-an",
            *get_video_encoder_args(),
            str(stage_reel),
        ]
        run_ffmpeg(cmd, cwd=job_dir, total_duration_s=clip_dur, cancel_event=cancel_event)
        shutil.copy2(stage_reel, reel_path)

    _emit("Packaging", 0.85, "Packaging")
    tg_target = float(telegram_target_mb if telegram_target_mb is not None else TELEGRAM_TARGET_MB_DEFAULT)
    tg_ok, tg_bytes, tg_skip_reason = encode_telegram_variant(
        reel_path, tg_path, duration_s=clip_dur, target_mb=tg_target, cancel_event=cancel_event
    )

    # Update subtitles.json, subtitles.txt, and info.json
    sub_payload = {
        "enabled": True,
        "mode": "fixsubs",
        "source": "fixsubs",
        "confidence": 100,
        "language": str(sub_meta.get("language") or ""),
        "style": active_style,
        "subpos": active_pos,
        "offset_s": round(active_offset, 3),
        "blocks": [b.to_dict() for b in blocks],
    }
    sub_json_path.write_text(json.dumps(sub_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "subtitles.txt").write_text(
        "\n".join(b.telugu + (f"\n{b.english}" if b.english else "") for b in blocks),
        encoding="utf-8",
    )
    info_data["subtitles"] = {
        **sub_meta,
        "enabled": True,
        "status": f"on (fixed via /fixsubs, style {active_style})",
        "style": active_style,
        "subpos": active_pos,
        "offset": round(active_offset, 3),
    }
    info_path.write_text(json.dumps(info_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    chosen = WindowCandidate(
        start_s=float(chosen_d.get("start_s", 0.0)),
        end_s=float(chosen_d.get("end_s", clip_dur)),
        score=float(chosen_d.get("score", 1.0)),
        source=str(chosen_d.get("source", "fixsubs")),
    )
    return JobResult(
        job_id=job_id,
        folder_path=folder,
        reel_path=reel_path,
        telegram_reel_path=tg_path if tg_ok else reel_path,
        cover_path=folder / "cover.jpg",
        caption_path=folder / "caption.txt",
        info_path=info_path,
        title=str(info_data.get("title") or song),
        url=url,
        song=song,
        hook_text=str(info_data.get("hook_text") or ""),
        chosen_window=chosen,
        candidates=[chosen],
        option_index=1,
        source_duration_s=float((info_data.get("durations") or {}).get("source_s", clip_dur)),
        clip_duration_s=round(clip_dur, 2),
        encoder_used=str(info_data.get("encoder_used") or ""),
        reel_size_bytes=reel_path.stat().st_size,
        telegram_size_bytes=tg_bytes if tg_ok else 0,
        telegram_skip_reason=tg_skip_reason,
        subtitles_requested=True,
        subtitles_enabled=True,
        subtitles_status=f"on (fixed via /fixsubs, style {active_style})",
        caption_source="fixsubs",
        caption_lang=str(sub_meta.get("language") or ""),
        subtitles_ass_path=ass_path,
        subtitles_json_path=sub_json_path,
        subtitles_txt_path=folder / "subtitles.txt",
        subtitle_mode="fixsubs",
        subtitle_confidence=100,
        subtitle_style=active_style,
        subtitle_pos=active_pos,
        subtitle_offset_s=active_offset,
        subtitle_phrases=[b.to_dict() for b in blocks],
        format_mode=format_mode,
        ffmpeg_command=format_command_for_display(cmd),
    )
