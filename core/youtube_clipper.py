"""YouTube Reel clipper: metadata, ranked best-30s window finder, and range download/render."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yt_dlp
from yt_dlp.utils import DownloadError, download_range_func

from config.constants import (
    DEFAULT_MAX_VIDEO_DURATION_S,
    MIN_SOURCE_HEIGHT,
    MIN_USABLE_HEIGHT,
    VIDEO_FADE_IN_S,
    VIDEO_FADE_OUT_S,
    YOUTUBE_OUTPUT_DIR,
)
from core.beat_utils import (
    AUDIO_SAMPLE_RATE,
    MusicWindow,
    compute_audio_energy_and_onsets,
    decode_audio_mono_16k,
    detect_beats_in_window,
)
from core.captions import generate_youtube_caption_text, record_history_entry
from core.ffmpeg_utils import (
    JobCancelledError,
    build_filter_graph,
    extract_best_cover_frame,
    format_command_for_display,
    get_video_encoder_args,
    job_temp_dir,
    load_filter_preset,
    probe_media,
    run_ffmpeg,
    sanitize_filename,
)

logger = logging.getLogger("meherr_reel_studio.youtube_clipper")

HQ_VIDEO_FORMAT = (
    "bestvideo[height>=1080][vcodec^=avc1]/"
    "bestvideo[height>=1080][vcodec^=vp9]/"
    "bestvideo[height>=1080][vcodec!*=av01]/"
    "bestvideo[height>=1080]/"
    "bestvideo[vcodec^=avc1]/"
    "bestvideo[vcodec^=vp9]/"
    "bestvideo"
)

NETWORK_RETRY_ATTEMPTS = 3
NETWORK_RETRY_DELAYS_S = (1.0, 3.0)


class YouTubeAccessError(RuntimeError):
    """Raised with an actionable explanation when yt-dlp cannot access a video."""


class PrivateVideoError(YouTubeAccessError):
    """Video is private."""


class AgeRestrictedError(YouTubeAccessError):
    """Video requires sign-in / age verification."""


class GeoBlockedError(YouTubeAccessError):
    """Video is geo-blocked."""


class VideoUnavailableError(YouTubeAccessError):
    """Video is removed, members-only, or unavailable."""


class LiveStreamError(YouTubeAccessError):
    """Live streams are not supported."""


class VideoTooLongError(YouTubeAccessError):
    """Video exceeds maximum allowed duration."""


class NoUsableStreamError(YouTubeAccessError):
    """No usable video stream (>=480p) was offered."""


class OutdatedYtDlpError(YouTubeAccessError):
    """yt-dlp extraction failed in a way that suggests updating yt-dlp."""


class NetworkAccessError(YouTubeAccessError):
    """Transient or persistent network error talking to YouTube."""


@dataclass(slots=True)
class YouTubeMetadata:
    """Extracted yt-dlp video metadata without downloading media."""

    url: str
    video_id: str
    title: str
    channel: str
    duration_s: float
    max_height: int
    is_live: bool = False
    language: str = ""
    heatmap: list[dict[str, Any]] = field(default_factory=list)
    subtitles: dict[str, Any] = field(default_factory=dict)
    automatic_captions: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WindowCandidate:
    """One ranked candidate continuous clip window."""

    start_s: float
    end_s: float
    score: float
    source: str  # "YouTube Most Replayed" | "Audio Energy Peak" | "Heatmap + Audio" | "Manual start"
    rank: int = 1
    confidence: float = 0.0

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_music_window(self) -> MusicWindow:
        """Convert to ``MusicWindow`` for caption/render compatibility."""
        return MusicWindow(
            start_s=round(self.start_s, 3),
            end_s=round(self.end_s, 3),
            source=self.source,
            confidence=round(self.confidence or self.score, 4),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "score": round(self.score, 4),
            "source": self.source,
            "rank": self.rank,
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WindowCandidate:
        return cls(
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            score=float(data.get("score", 0.0)),
            source=str(data.get("source", "Audio Energy Peak")),
            rank=int(data.get("rank", 1)),
            confidence=float(data.get("confidence", data.get("score", 0.0))),
        )


@dataclass(slots=True)
class YouTubeRenderResult:
    """Exported files and provenance from a YouTube Reel build."""

    video_path: Path
    cover_path: Path
    caption_path: Path
    music_window: MusicWindow
    low_res_warning: bool = False
    actual_source_height: int = 0
    candidates: list[WindowCandidate] = field(default_factory=list)
    reference_path: Path | None = None
    ffmpeg_command: str = ""
    filter_graph: str = ""
    dry_run: bool = False


def _is_transient_network_message(msg: str) -> bool:
    low = msg.lower()
    markers = (
        "timed out",
        "timeout",
        "connection reset",
        "connection aborted",
        "connection refused",
        "remote end closed",
        "temporarily unavailable",
        "name resolution",
        "getaddrinfo",
        "urlopen error",
        "incomplete read",
        "http error 500",
        "http error 502",
        "http error 503",
        "http error 504",
        "network is unreachable",
        "ssl",
        "ffmpeg exited with code 3436169992",
        "ffmpeg exited with code -858797304",
    )
    return any(m in low for m in markers)


def _translate_yt_error(exc: Exception) -> YouTubeAccessError:
    msg = str(exc)
    low = msg.lower()
    if "private video" in low:
        return PrivateVideoError("This YouTube video is private and cannot be accessed.")
    if "sign in to confirm your age" in low or "age-restricted" in low:
        return AgeRestrictedError("This video is age-restricted on YouTube and requires sign-in cookies.")
    if "not available in your country" in low or "geo" in low or "uploader has not made this video available" in low:
        return GeoBlockedError("This video is geo-blocked in your region.")
    if "members-only" in low or "join this channel" in low:
        return VideoUnavailableError("This video is members-only.")
    if "video unavailable" in low or "has been removed" in low or "account associated with this video has been terminated" in low:
        return VideoUnavailableError("This YouTube video is unavailable or has been removed.")
    if "live stream" in low or "this live event will begin" in low or "is live" in low:
        return LiveStreamError("Live streams and upcoming premieres are not supported.")
    if "requested format is not available" in low or "no video formats found" in low:
        return NoUsableStreamError("No usable video stream was found for this YouTube video.")
    if (
        "nsig" in low
        or "unable to extract" in low
        or "signature extraction" in low
        or "http error 403" in low
        or "confirm you're not a bot" in low
        or "confirm you\u2019re not a bot" in low
    ):
        return OutdatedYtDlpError(
            "YouTube extraction failed (yt-dlp may be outdated). Try running /updateytdlp."
        )
    if _is_transient_network_message(low):
        return NetworkAccessError(f"Network error while contacting YouTube: {exc}")
    return YouTubeAccessError(f"YouTube extraction failed: {exc}")


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled by user.")


def _run_with_network_retries(
    fn: Callable[[], Any],
    cancel_event: threading.Event | None = None,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(NETWORK_RETRY_ATTEMPTS):
        _check_cancelled(cancel_event)
        try:
            return fn()
        except JobCancelledError:
            raise
        except Exception as exc:
            translated = exc if isinstance(exc, YouTubeAccessError) else _translate_yt_error(exc)
            last_exc = translated
            is_retryable = isinstance(translated, NetworkAccessError) or _is_transient_network_message(str(exc))
            if not is_retryable or attempt >= NETWORK_RETRY_ATTEMPTS - 1:
                raise translated from exc
            delay = NETWORK_RETRY_DELAYS_S[min(attempt, len(NETWORK_RETRY_DELAYS_S) - 1)]
            logger.warning(
                "YouTube network error (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1,
                NETWORK_RETRY_ATTEMPTS,
                delay,
                translated,
            )
            if cancel_event is not None:
                if cancel_event.wait(delay):
                    raise JobCancelledError("Job cancelled during retry backoff.") from exc
            else:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def extract_youtube_info(
    url: str,
    cancel_event: threading.Event | None = None,
    max_duration_s: float | None = DEFAULT_MAX_VIDEO_DURATION_S,
) -> YouTubeMetadata:
    """Fetch video metadata via ``yt-dlp.extract_info(download=False)`` with retries and validation."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "cachedir": False,
    }

    def _extract() -> Any:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(url, download=False)

    info = _run_with_network_retries(_extract, cancel_event=cancel_event)

    if not isinstance(info, dict):
        raise YouTubeAccessError("Could not retrieve video metadata from URL.")

    is_live = bool(info.get("is_live")) or str(info.get("live_status", "")).lower() in (
        "is_live",
        "is_upcoming",
    )
    if is_live:
        raise LiveStreamError("Live streams and upcoming premieres are not supported.")

    duration_s = float(info.get("duration") or 0.0)
    if max_duration_s is not None and max_duration_s > 0 and duration_s > max_duration_s:
        hrs = max_duration_s / 3600.0
        raise VideoTooLongError(
            f"Video is too long ({duration_s / 60.0:.0f} min > {hrs:.1f} hour limit)."
        )

    formats = info.get("formats") or []
    max_h = 0
    for fmt in formats:
        h = fmt.get("height")
        vcodec = str(fmt.get("vcodec") or "")
        if isinstance(h, int) and vcodec != "none" and h > max_h:
            max_h = h
    if max_h == 0:
        for fmt in formats:
            h = fmt.get("height")
            if isinstance(h, int) and h > max_h:
                max_h = h

    if formats and max_h > 0 and max_h < MIN_USABLE_HEIGHT:
        raise NoUsableStreamError(
            f"No usable video stream found (highest resolution is {max_h}p, minimum is {MIN_USABLE_HEIGHT}p)."
        )

    orig_lang = str(info.get("language") or "").strip()
    if not orig_lang:
        for fmt in formats:
            flang = str(fmt.get("language") or "").strip()
            if flang and flang.lower() not in ("none", "und"):
                orig_lang = flang
                break

    return YouTubeMetadata(
        url=url,
        video_id=str(info.get("id", "")),
        title=str(info.get("title", "youtube_reel")),
        channel=str(info.get("uploader", info.get("channel", ""))),
        duration_s=duration_s,
        max_height=max_h,
        is_live=is_live,
        language=orig_lang,
        heatmap=list(info.get("heatmap") or []),
        subtitles=dict(info.get("subtitles") or {}),
        automatic_captions=dict(info.get("automatic_captions") or {}),
    )


def search_youtube_songs(
    query: str,
    max_results: int = 3,
    cancel_event: threading.Event | None = None,
) -> list[dict[str, Any]]:
    """Search YouTube via ``yt-dlp`` ``ytsearchN:`` and return candidate song URLs + titles."""
    cleaned = str(query or "").strip()
    if not cleaned:
        return []
    n = max(1, min(5, int(max_results)))
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": True,
        "noplaylist": True,
        "cachedir": False,
    }

    def _search() -> Any:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            return ydl.extract_info(f"ytsearch{n}:{cleaned}", download=False)

    info = _run_with_network_retries(_search, cancel_event=cancel_event)
    entries = (info or {}).get("entries") or []
    results: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        vid = str(entry.get("id") or "").strip()
        url = str(entry.get("url") or entry.get("webpage_url") or "").strip()
        if not url.startswith("http") and vid:
            url = f"https://www.youtube.com/watch?v={vid}"
        if not url:
            continue
        results.append(
            {
                "url": url,
                "video_id": vid,
                "title": str(entry.get("title") or cleaned),
                "channel": str(entry.get("uploader") or entry.get("channel") or ""),
                "duration_s": float(entry.get("duration") or 0.0),
            }
        )
    return results


def _make_cancel_hook(cancel_event: threading.Event | None) -> list[Callable[[dict[str, Any]], None]]:
    if cancel_event is None:
        return []

    def _hook(_d: dict[str, Any]) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("Download cancelled by user.")

    return [_hook]


def download_audio_for_analysis(
    url: str,
    dest_dir: Path,
    start_s: float | None = None,
    end_s: float | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download best audio (full or ranged) into ``dest_dir`` (inside ``.tmp/``)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(dest_dir / "audio_src.%(ext)s")
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "cachedir": False,
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "progress_hooks": _make_cancel_hook(cancel_event),
    }
    if start_s is not None and end_s is not None and end_s > start_s:
        opts["download_ranges"] = download_range_func(None, [(start_s, end_s)])
        opts["force_keyframes_at_cuts"] = True

    def _dl(dl_opts: dict[str, Any]) -> None:
        for leftover in dest_dir.glob("audio_src.*"):
            leftover.unlink(missing_ok=True)
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.download([url])

    try:
        _run_with_network_retries(lambda: _dl(opts), cancel_event=cancel_event)
    except Exception as exc:
        if "download_ranges" in opts and "ffmpeg exited with code" in str(exc).lower():
            logger.warning("Ranged audio download failed (%s); falling back to full audio download.", exc)
            fallback_opts = {k: v for k, v in opts.items() if k not in ("download_ranges", "force_keyframes_at_cuts")}
            _run_with_network_retries(lambda: _dl(fallback_opts), cancel_event=cancel_event)
        else:
            raise

    matches = sorted(dest_dir.glob("audio_src.*"))
    if not matches:
        raise RuntimeError("Audio download produced no file.")
    return matches[0]


def download_hq_range(
    url: str,
    start_s: float,
    end_s: float,
    dest_stem: Path,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, int, bool]:
    """Download a single range at >=1080p (avc1/vp9 preferred over av1) with download_ranges."""
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    outtmpl = f"{dest_stem}.%(ext)s"
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "cachedir": False,
        "format": HQ_VIDEO_FORMAT,
        "outtmpl": outtmpl,
        "download_ranges": download_range_func(None, [(max(0.0, start_s), end_s)]),
        "force_keyframes_at_cuts": True,
        "progress_hooks": _make_cancel_hook(cancel_event),
    }

    def _dl(dl_opts: dict[str, Any], stem: Path) -> None:
        for leftover in stem.parent.glob(f"{stem.name}.*"):
            leftover.unlink(missing_ok=True)
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.download([url])

    try:
        _run_with_network_retries(lambda: _dl(opts, dest_stem), cancel_event=cancel_event)
    except Exception as exc:
        if "ffmpeg exited with code" not in str(exc).lower():
            raise
        logger.warning("Ranged HQ download failed via ffmpeg (%s); falling back to native download + local trim.", exc)
        full_stem = dest_stem.parent / f"{dest_stem.name}_full"
        fallback_opts = {
            k: v
            for k, v in opts.items()
            if k not in ("download_ranges", "force_keyframes_at_cuts")
        }
        fallback_opts["outtmpl"] = f"{full_stem}.%(ext)s"
        _run_with_network_retries(lambda: _dl(fallback_opts, full_stem), cancel_event=cancel_event)
        full_matches = sorted(full_stem.parent.glob(f"{full_stem.name}.*"))
        if not full_matches:
            raise NoUsableStreamError(f"Fallback HQ download produced no file for {start_s:.1f}-{end_s:.1f}") from exc
        full_file = full_matches[0]
        trim_start = max(0.0, float(start_s))
        trim_dur = max(0.5, float(end_s) - trim_start)
        trimmed_file = dest_stem.parent / f"{dest_stem.name}{full_file.suffix}"
        try:
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-y",
                    "-ss",
                    f"{trim_start:.3f}",
                    "-i",
                    str(full_file),
                    "-t",
                    f"{trim_dur:.3f}",
                    "-c",
                    "copy",
                    "-avoid_negative_ts",
                    "make_zero",
                    str(trimmed_file),
                ],
                total_duration_s=trim_dur,
                cancel_event=cancel_event,
            )
        finally:
            full_file.unlink(missing_ok=True)

    matches = sorted(dest_stem.parent.glob(f"{dest_stem.name}.*"))
    if not matches:
        raise NoUsableStreamError(f"HQ range download produced no file for {start_s:.1f}-{end_s:.1f}")
    downloaded = matches[0]
    info = probe_media(downloaded)
    if info.height > 0 and info.height < MIN_USABLE_HEIGHT:
        raise NoUsableStreamError(
            f"Downloaded stream height is {info.height}p (< {MIN_USABLE_HEIGHT}p minimum)."
        )
    low_res = 0 < info.height < MIN_SOURCE_HEIGHT
    return downloaded, info.height, low_res


def _normalize_array(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros_like(arr, dtype=np.float64)
    vals = arr[finite_mask]
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    if hi - lo <= 1e-9:
        out = np.zeros_like(arr, dtype=np.float64)
        out[finite_mask] = 0.5 if hi > 0 else 0.0
        return out
    out = np.zeros_like(arr, dtype=np.float64)
    out[finite_mask] = (arr[finite_mask] - lo) / (hi - lo)
    return out


def _compute_heatmap_window_scores(
    heatmap: Sequence[dict[str, Any]] | None,
    win_secs: int,
    n_secs: int,
    video_duration_s: float,
) -> np.ndarray | None:
    """Compute per-second-start sliding-window heatmap averages with edge & intro penalties."""
    if not heatmap or n_secs <= 0 or win_secs <= 0:
        return None

    values = np.zeros(n_secs, dtype=np.float64)
    for bucket in heatmap:
        try:
            b_start = float(bucket.get("start_time", 0.0))
            b_end = float(bucket.get("end_time", b_start))
            b_val = float(bucket.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        i0 = max(0, int(np.floor(b_start)))
        i1 = min(n_secs, int(np.ceil(b_end)))
        if i1 > i0:
            values[i0:i1] = np.maximum(values[i0:i1], b_val)

    if float(np.max(values)) <= 0.0:
        return None

    eff_win = min(win_secs, n_secs)
    cumsum = np.concatenate(([0.0], np.cumsum(values)))
    max_s = max(0, n_secs - eff_win)
    raw_avgs = np.full(max_s + 1, np.nan, dtype=np.float64)
    for s in range(max_s + 1):
        raw_avgs[s] = float((cumsum[s + eff_win] - cumsum[s]) / eff_win)

    # Ignore first 8s and last 8s for videos longer than 60s
    edge_skip = 8 if video_duration_s > 60.0 and (n_secs - 16) >= eff_win else 0
    scores = raw_avgs.copy()
    if edge_skip > 0:
        scores[:edge_skip] = np.nan
        last_valid = max(edge_skip, n_secs - edge_skip - eff_win)
        if last_valid + 1 < len(scores):
            scores[last_valid + 1 :] = np.nan

    # Penalize windows starting within the first 15% of a long video unless clearly the peak
    if video_duration_s > 60.0:
        intro_cutoff = int(np.floor(0.15 * video_duration_s))
        valid_outside = [
            scores[s]
            for s in range(intro_cutoff, len(scores))
            if np.isfinite(scores[s])
        ]
        outside_max = max(valid_outside) if valid_outside else 0.0
        for s in range(min(intro_cutoff, len(scores))):
            if np.isfinite(scores[s]):
                # "Clearly the peak": strongly above anything outside the first 15%
                is_clear_peak = scores[s] >= max(0.85, outside_max + 0.12)
                if not is_clear_peak:
                    scores[s] *= 0.65

    return scores


def _compute_audio_window_scores(
    samples: np.ndarray,
    sr: int,
    win_secs: int,
    video_duration_s: float,
) -> np.ndarray | None:
    """Compute per-second-start sliding-window scores from RMS + spectral-flux onsets."""
    if samples.size == 0:
        return None

    rms, onsets = compute_audio_energy_and_onsets(samples, sr)
    n_secs = len(rms)
    if n_secs <= 0:
        return None

    def _robust_norm(arr: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(arr, 98)) if arr.size else 1.0
        lo = float(np.min(arr)) if arr.size else 0.0
        if hi - lo <= 1e-9:
            return np.zeros_like(arr, dtype=np.float64)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    rms_n = _robust_norm(rms)
    onsets_n = _robust_norm(onsets)
    score_1s = 0.65 * rms_n + 0.35 * onsets_n

    eff_win = min(win_secs, n_secs)
    max_s = max(0, n_secs - eff_win)
    scores = np.full(max_s + 1, np.nan, dtype=np.float64)

    edge_skip = 10 if video_duration_s > 60.0 and (n_secs - 20) >= eff_win else 0
    hi_sec = max(edge_skip, n_secs - edge_skip - eff_win)

    for s in range(edge_skip, min(max_s, hi_sec) + 1):
        seg = score_1s[s : s + eff_win]
        mean_e = float(np.mean(seg))
        p20_e = float(np.percentile(seg, 20))
        scores[s] = 0.75 * mean_e + 0.25 * p20_e

    return scores


def _detect_phrase_starts(
    samples: np.ndarray,
    sr: int,
    rms_hop_s: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times_s, rms_fine, phrase_start_times_s)`` at 50ms resolution."""
    hop = max(1, int(round(rms_hop_s * sr)))
    win = max(hop, int(round(0.10 * sr)))
    if len(samples) < win:
        rms = np.array([float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0])
        times = np.array([0.0], dtype=np.float64)
        return times, rms, np.array([], dtype=np.float64)

    n_frames = 1 + (len(samples) - win) // hop
    # Vectorized strided RMS
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = samples[idx].astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    times = (np.arange(n_frames) * hop) / float(sr)

    med_rms = float(np.median(rms)) if rms.size else 0.0
    if med_rms <= 1e-8 or len(rms) < 12:
        return times, rms, np.array([], dtype=np.float64)

    # Silence-to-sound transitions: quiet preceding 0.25s (< 0.45*med), louder next 0.25s (>= 0.70*med)
    look = max(2, int(round(0.25 / rms_hop_s)))
    phrases: list[float] = []
    last_added = -10.0
    for i in range(look, len(rms) - look):
        prev_e = float(np.mean(rms[i - look : i]))
        next_e = float(np.mean(rms[i : i + look]))
        if prev_e < 0.45 * med_rms and next_e >= 0.70 * med_rms and next_e >= prev_e * 1.65:
            t_cur = float(times[i])
            if t_cur - last_added >= 0.6:
                phrases.append(t_cur)
                last_added = t_cur

    return times, rms, np.asarray(phrases, dtype=np.float64)


def _snap_candidate_bounds(
    raw_start_s: float,
    duration_s: float,
    total_duration_s: float,
    samples: np.ndarray | None,
    sr: int,
    times_fine: np.ndarray | None,
    rms_fine: np.ndarray | None,
    phrase_starts: np.ndarray | None,
    lyric_starts_s: Sequence[float] | None,
) -> tuple[float, float]:
    """Snap start within ±1.5s to onset/beat/sung-phrase and adjust end ±1s to a low-energy dip.

    Keeps final clip duration strictly within ``[duration_s - 0.5, duration_s + 0.5]``
    (i.e. 29.5–30.5s for a 30s target) when the source video is long enough.
    """
    raw_end_s = min(total_duration_s, raw_start_s + duration_s)
    if total_duration_s <= duration_s:
        return 0.0, round(total_duration_s, 3)

    min_dur = min(total_duration_s, max(1.0, duration_s - 0.5))
    max_dur = min(total_duration_s, duration_s + 0.5)
    max_start_allowed = max(0.0, total_duration_s - min_dur)

    snapped_start = raw_start_s
    snapped_via_lyric = False

    # 1. Lyric starts (if provided) within ±1.5s
    if lyric_starts_s:
        lyric_cands = [float(t) for t in lyric_starts_s if abs(float(t) - raw_start_s) <= 1.5]
        if lyric_cands:
            snapped_start = min(lyric_cands, key=lambda t: abs(t - raw_start_s))
            snapped_via_lyric = True

    # 2. Sung phrase transition (silence-to-sound) or strong beat/onset within ±1.5s
    if not snapped_via_lyric and samples is not None and samples.size >= sr:
        found_phrase = False
        if phrase_starts is not None and phrase_starts.size > 0:
            diffs = np.abs(phrase_starts - raw_start_s)
            idx = int(np.argmin(diffs))
            if float(diffs[idx]) <= 1.5:
                snapped_start = float(phrase_starts[idx])
                found_phrase = True

        if not found_phrase:
            pad_lo = max(0.0, raw_start_s - 2.5)
            pad_hi = min(total_duration_s, raw_start_s + 2.5)
            s_i = int(pad_lo * sr)
            e_i = int(pad_hi * sr)
            if e_i - s_i >= sr // 2:
                beats = detect_beats_in_window(samples[s_i:e_i], sr, offset_s=pad_lo)
                if beats.size > 0:
                    diffs = np.abs(beats - raw_start_s)
                    idx = int(np.argmin(diffs))
                    if float(diffs[idx]) <= 1.5:
                        snapped_start = float(beats[idx])

    # Clamp start strictly within ±1.5s of raw_start and valid bounds
    snapped_start = max(0.0, min(max_start_allowed, raw_start_s + 1.5, max(raw_start_s - 1.5, snapped_start)))

    # Adjust end by up to ±1.0s of raw_end to a low-energy point, keeping duration in [D-0.5, D+0.5]
    nominal_end = min(total_duration_s, snapped_start + duration_s)
    end_lo = max(snapped_start + min_dur, raw_end_s - 1.0)
    end_hi = min(total_duration_s, snapped_start + max_dur, raw_end_s + 1.0)
    snapped_end = min(end_hi, max(end_lo, nominal_end))

    if (
        times_fine is not None
        and rms_fine is not None
        and times_fine.size >= 5
        and end_hi > end_lo + 0.05
    ):
        # Smooth RMS with a 3-tap (150ms) window so we locate a genuine pause/breath
        smooth_rms = np.convolve(rms_fine, np.array([0.25, 0.5, 0.25]), mode="same")
        mask = (times_fine >= end_lo) & (times_fine <= end_hi)
        if np.any(mask):
            cand_times = times_fine[mask]
            cand_rms = smooth_rms[mask]
            if float(np.max(cand_rms) - np.min(cand_rms)) > 1e-6:
                min_idx = int(np.argmin(cand_rms))
                snapped_end = float(cand_times[min_idx])

    snapped_start = round(float(snapped_start), 3)
    snapped_end = round(float(min(total_duration_s, max(snapped_start + min_dur, snapped_end))), 3)
    return snapped_start, snapped_end


def rank_candidate_windows(
    duration_s: float,
    video_duration_s: float,
    heatmap: Sequence[dict[str, Any]] | None = None,
    samples: np.ndarray | None = None,
    sr: int = AUDIO_SAMPLE_RATE,
    top_k: int = 5,
    lyric_starts_s: Sequence[float] | None = None,
) -> list[WindowCandidate]:
    """Rank up to ``top_k`` non-overlapping candidate windows using heatmap and/or audio.

    Rules enforced:
      - Heatmap skips first/last 8s (>60s videos) and penalizes first 15% unless clearly peak.
      - Audio uses 1s RMS + spectral-flux onset density, skipping first/last 10s (>60s videos).
      - When both signals exist, combines normalized scores: 0.6 * heatmap + 0.4 * audio.
      - Selected candidates overlap by <= 50% with any higher-ranked candidate.
      - Each candidate's start is snapped within ±1.5s and end adjusted within ±1.0s
        to a low-energy point while keeping duration within [D-0.5, D+0.5].
    """
    total_dur = max(1.0, float(video_duration_s or 0.0))
    target_dur = max(1.0, min(float(duration_s), total_dur))
    if total_dur <= target_dur + 0.25:
        return [
            WindowCandidate(
                start_s=0.0,
                end_s=round(total_dur, 3),
                score=1.0,
                source="YouTube Most Replayed" if heatmap else "Audio Energy Peak",
                rank=1,
                confidence=0.85,
            )
        ]

    has_samples = samples is not None and samples.size > 0
    if has_samples:
        assert samples is not None
        aud_scores = _compute_audio_window_scores(samples, sr, int(round(target_dur)), total_dur)
    else:
        aud_scores = None

    n_secs = len(aud_scores) + int(round(target_dur)) - 1 if aud_scores is not None else int(np.floor(total_dur))
    n_secs = max(1, n_secs)
    win_secs = max(1, min(n_secs, int(round(target_dur))))

    hm_scores = _compute_heatmap_window_scores(heatmap, win_secs, n_secs, total_dur)

    if hm_scores is not None and aud_scores is not None:
        common_len = min(len(hm_scores), len(aud_scores))
        hm_slice = hm_scores[:common_len]
        aud_slice = aud_scores[:common_len]
        valid = np.isfinite(hm_slice) & np.isfinite(aud_slice)
        if not np.any(valid):
            valid = np.isfinite(hm_slice) | np.isfinite(aud_slice)
        hm_norm = _normalize_array(np.where(valid, hm_slice, np.nan))
        aud_norm = _normalize_array(np.where(valid, aud_slice, np.nan))
        combined = np.where(valid, 0.6 * hm_norm + 0.4 * aud_norm, np.nan)
        source_label = "Heatmap + Audio"
    elif hm_scores is not None:
        combined = _normalize_array(hm_scores)
        valid = np.isfinite(hm_scores)
        combined = np.where(valid, combined, np.nan)
        source_label = "YouTube Most Replayed"
    elif aud_scores is not None:
        combined = _normalize_array(aud_scores)
        valid = np.isfinite(aud_scores)
        combined = np.where(valid, combined, np.nan)
        source_label = "Audio Energy Peak"
    else:
        # Degenerate fallback if neither heatmap nor audio samples were available
        return [
            WindowCandidate(
                start_s=0.0,
                end_s=round(target_dur, 3),
                score=0.5,
                source="Audio Energy Peak",
                rank=1,
                confidence=0.5,
            )
        ]

    # Sort all valid candidate starts descending by score
    valid_indices = [i for i in range(len(combined)) if np.isfinite(combined[i])]
    if not valid_indices:
        valid_indices = [0]
        combined = np.array([0.5], dtype=np.float64)

    valid_indices.sort(key=lambda idx: (-float(combined[idx]), idx))

    # Greedily select up to top_k candidates with <= 50% overlap
    raw_picked: list[tuple[float, float, float]] = []
    for s_idx in valid_indices:
        cand_s = float(s_idx)
        cand_e = min(total_dur, cand_s + target_dur)
        cand_len = max(1e-6, cand_e - cand_s)
        cand_score = float(combined[s_idx])

        overlaps = False
        for ps, pe, _ in raw_picked:
            ov = max(0.0, min(cand_e, pe) - max(cand_s, ps))
            denom = max(1e-6, min(cand_len, pe - ps))
            if (ov / denom) > 0.50:
                overlaps = True
                break
        if not overlaps:
            raw_picked.append((cand_s, cand_e, cand_score))
            if len(raw_picked) >= top_k:
                break

    # Precompute 50ms RMS envelope + phrase starts once if audio is present
    if has_samples:
        assert samples is not None
        times_fine, rms_fine, phrase_starts = _detect_phrase_starts(samples, sr)
    else:
        times_fine, rms_fine, phrase_starts = None, None, None

    med_score = float(np.nanmedian(combined)) if np.any(np.isfinite(combined)) else 0.5
    results: list[WindowCandidate] = []
    for rank_idx, (raw_s, _raw_e, sc) in enumerate(raw_picked, start=1):
        snap_s, snap_e = _snap_candidate_bounds(
            raw_start_s=raw_s,
            duration_s=target_dur,
            total_duration_s=total_dur,
            samples=samples if has_samples else None,
            sr=sr,
            times_fine=times_fine,
            rms_fine=rms_fine,
            phrase_starts=phrase_starts,
            lyric_starts_s=lyric_starts_s,
        )
        margin = max(0.0, sc - med_score) / max(1e-6, sc) if sc > 0 else 0.0
        conf = float(np.clip(0.50 + 0.45 * margin, 0.30, 0.99))
        results.append(
            WindowCandidate(
                start_s=snap_s,
                end_s=snap_e,
                score=round(float(sc), 4),
                source=source_label,
                rank=rank_idx,
                confidence=round(conf, 4),
            )
        )

    return results


def find_candidate_windows(
    metadata: YouTubeMetadata,
    duration_s: float,
    job_dir: Path,
    manual_start_s: float | None = None,
    lyric_starts_s: Sequence[float] | None = None,
    top_k: int = 5,
    cancel_event: threading.Event | None = None,
    download_audio: bool = True,
) -> list[WindowCandidate]:
    """Locate the top-K non-overlapping continuous clip windows for a YouTube video."""
    _check_cancelled(cancel_event)
    total_dur = float(metadata.duration_s or 0.0)

    if manual_start_s is not None:
        max_s = max(0.0, total_dur - 1.0) if total_dur > 1.0 else max(0.0, manual_start_s)
        start = max(0.0, min(float(manual_start_s), max_s))
        end = min(total_dur, start + duration_s) if total_dur > 0 else (start + duration_s)
        return [
            WindowCandidate(
                start_s=round(start, 2),
                end_s=round(end, 2),
                score=1.0,
                source="Manual start",
                rank=1,
                confidence=1.0,
            )
        ]

    samples: np.ndarray | None = None
    sr = AUDIO_SAMPLE_RATE
    if download_audio:
        try:
            audio_path = download_audio_for_analysis(
                metadata.url,
                job_dir,
                cancel_event=cancel_event,
            )
            _check_cancelled(cancel_event)
            samples, sr = decode_audio_mono_16k(audio_path)
        except JobCancelledError:
            raise
        except Exception as exc:
            if metadata.heatmap:
                logger.warning("Audio analysis download failed (%s); falling back to heatmap only.", exc)
                samples = None
            else:
                raise

    return rank_candidate_windows(
        duration_s=duration_s,
        video_duration_s=total_dur or (len(samples) / sr if samples is not None else duration_s),
        heatmap=metadata.heatmap,
        samples=samples,
        sr=sr,
        top_k=top_k,
        lyric_starts_s=lyric_starts_s,
    )


def resolve_music_window_and_beats(
    metadata: YouTubeMetadata,
    duration_s: float,
    job_dir: Path,
    manual_start_s: float | None = None,
    lyric_starts_s: Sequence[float] | None = None,
) -> tuple[MusicWindow, np.ndarray]:
    """Compatibility helper returning the #1 window and beat timestamps within it."""
    candidates = find_candidate_windows(
        metadata=metadata,
        duration_s=duration_s,
        job_dir=job_dir,
        manual_start_s=manual_start_s,
        lyric_starts_s=lyric_starts_s,
        top_k=5,
    )
    best = candidates[0]
    win = best.to_music_window()
    aud_matches = sorted(job_dir.glob("audio_src.*"))
    if aud_matches:
        samples, sr = decode_audio_mono_16k(
            aud_matches[0], start_s=win.start_s, duration_s=max(1.0, win.end_s - win.start_s)
        )
        beats = detect_beats_in_window(samples, sr, offset_s=win.start_s)
    else:
        beats = np.array([], dtype=np.float64)
    return win, beats


def render_continuous_reel(
    url: str,
    duration_s: float = 30.0,
    manual_music_start_s: float | None = None,
    song_name: str = "",
    hook_text: str = "",
    preset: dict[str, Any] | None = None,
    ass_path: Path | None = None,
    save_reference: bool = False,
    output_dir: Path = YOUTUBE_OUTPUT_DIR,
    lyric_starts_s: Sequence[float] | None = None,
    option_rank: int = 1,
    dry_run: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> YouTubeRenderResult:
    """Download exact high-res range for a continuous reel and render with Signature Filter."""
    active_preset = dict(preset) if preset is not None else load_filter_preset()

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0.0, min(1.0, frac)), msg)

    _check_cancelled(cancel_event)
    _report(0.05, "Fetching YouTube metadata...")
    if dry_run:
        metadata = YouTubeMetadata(
            url=url,
            video_id="dryrun",
            title=song_name or "DryRun_Continuous_Reel",
            channel="CLI",
            duration_s=240.0,
            max_height=1080,
        )
    else:
        metadata = extract_youtube_info(url, cancel_event=cancel_event)

    title_stem = sanitize_filename(metadata.title)
    out_dir = Path(output_dir)
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    dur_int = int(round(duration_s))
    video_out = out_dir / f"{title_stem}_{dur_int}s.mp4"
    cover_out = out_dir / f"{title_stem}_{dur_int}s_cover.jpg"
    caption_out = out_dir / f"{title_stem}_caption.txt"
    ref_out: Path | None = None

    with job_temp_dir("yt_cont") as job_dir:
        _report(0.15, "Finding best continuous window...")
        if dry_run:
            s0 = manual_music_start_s if manual_music_start_s is not None else 60.0
            candidates = [
                WindowCandidate(
                    start_s=s0,
                    end_s=s0 + duration_s,
                    score=0.95,
                    source="Manual start" if manual_music_start_s is not None else "Heatmap + Audio",
                    rank=1,
                    confidence=0.95,
                )
            ]
        else:
            candidates = find_candidate_windows(
                metadata=metadata,
                duration_s=duration_s,
                job_dir=job_dir,
                manual_start_s=manual_music_start_s,
                lyric_starts_s=lyric_starts_s,
                top_k=5,
                cancel_event=cancel_event,
            )

        pick_idx = (max(1, int(option_rank)) - 1) % len(candidates)
        chosen = candidates[pick_idx]
        music_win = chosen.to_music_window()

        pad = 1.5
        dl_start = max(0.0, music_win.start_s - pad)
        dl_end = min(metadata.duration_s or (music_win.end_s + pad), music_win.end_s + pad)
        trim_offset = music_win.start_s - dl_start
        actual_dur = max(1.0, music_win.end_s - music_win.start_s)

        if dry_run:
            spec = build_filter_graph(
                active_preset,
                mode="youtube",
                options={
                    "src_width": 1920,
                    "src_height": max(MIN_SOURCE_HEIGHT, metadata.max_height or 1080),
                    "duration_s": actual_dur,
                    "pre_filter": f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS",
                    "hook_text": hook_text,
                    "ass_filename": "subtitles.ass" if ass_path else None,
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
                "continuous_out.mp4",
            ]
            run_ffmpeg(cmd, cwd=job_dir, total_duration_s=actual_dur, dry_run=True)
            return YouTubeRenderResult(
                video_path=video_out,
                cover_path=cover_out,
                caption_path=caption_out,
                music_window=music_win,
                low_res_warning=bool(metadata.max_height and metadata.max_height < MIN_SOURCE_HEIGHT),
                actual_source_height=metadata.max_height,
                candidates=candidates,
                ffmpeg_command=format_command_for_display(cmd),
                filter_graph=spec.filter_complex,
                dry_run=True,
            )

        _check_cancelled(cancel_event)
        _report(0.30, "Downloading >=1080p range...")
        hq_file, actual_h, low_res = download_hq_range(
            url, dl_start, dl_end, job_dir / "hq_range", cancel_event=cancel_event
        )
        hq_info = probe_media(hq_file)

        ass_rel: str | None = None
        if ass_path and Path(ass_path).is_file():
            ass_rel = "subtitles.ass"
            shutil.copy2(ass_path, job_dir / ass_rel)

        spec = build_filter_graph(
            active_preset,
            mode="youtube",
            options={
                "job_dir": job_dir,
                "src_width": hq_info.width or 1920,
                "src_height": hq_info.height or 1080,
                "duration_s": actual_dur,
                "pre_filter": f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS",
                "hook_text": hook_text,
                "ass_filename": ass_rel,
                "fade_in_s": VIDEO_FADE_IN_S,
                "fade_out_s": VIDEO_FADE_OUT_S,
            },
        )

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            hq_file.name,
            *[a for sub in spec.extra_inputs for a in sub],
            "-filter_complex",
            spec.filter_complex,
            "-map",
            spec.output_label,
            "-an",
            *get_video_encoder_args(),
            "continuous_out.mp4",
        ]
        _report(0.50, "Applying Signature Filter & rendering...")
        run_ffmpeg(
            cmd,
            cwd=job_dir,
            total_duration_s=actual_dur,
            progress_cb=lambda f, m: _report(0.50 + f * 0.38, m),
            cancel_event=cancel_event,
        )
        shutil.copy2(job_dir / "continuous_out.mp4", video_out)

        if save_reference:
            ref_audio = download_audio_for_analysis(
                url,
                job_dir / "ref_aud",
                start_s=music_win.start_s,
                end_s=music_win.end_s,
                cancel_event=cancel_event,
            )
            ref_out = out_dir / f"{title_stem}_{dur_int}s_REFERENCE_DO_NOT_UPLOAD.mp4"
            ref_cmd = [
                "ffmpeg",
                "-hide_banner",
                "-y",
                "-i",
                "continuous_out.mp4",
                "-i",
                str(ref_audio),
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
            ]
            run_ffmpeg(ref_cmd, cwd=job_dir, cancel_event=cancel_event)
            shutil.copy2(job_dir / "ref_out.mp4", ref_out)

    _report(0.92, "Extracting cover & captions...")
    extract_best_cover_frame(video_out, cover_out, min_time_s=1.0)
    caption_txt = generate_youtube_caption_text(
        title=metadata.title,
        song_name=song_name or metadata.title,
        music_start_s=music_win.start_s,
        music_end_s=music_win.end_s,
        music_source=music_win.source,
        confidence=music_win.confidence,
        hook_text=hook_text,
    )
    caption_out.write_text(caption_txt, encoding="utf-8")

    record_history_entry(
        {
            "kind": "youtube_continuous",
            "title": metadata.title,
            "video_path": str(video_out),
            "cover_path": str(cover_out),
            "caption_path": str(caption_out),
            "duration_s": round(actual_dur, 2),
            "look": active_preset.get("active_look", "Meherr Dark (Default)"),
        }
    )

    _report(1.0, "Continuous Reel ready!")
    return YouTubeRenderResult(
        video_path=video_out,
        cover_path=cover_out,
        caption_path=caption_out,
        music_window=music_win,
        low_res_warning=low_res,
        actual_source_height=actual_h,
        candidates=candidates,
        reference_path=ref_out,
        ffmpeg_command=format_command_for_display(cmd),
        filter_graph=spec.filter_complex,
    )
