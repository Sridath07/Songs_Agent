"""Audio energy, YouTube heatmap window selection, and beat detection utilities."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import signal

logger = logging.getLogger("meherr_reel_studio.beat_utils")

AUDIO_SAMPLE_RATE = 16000


@dataclass(slots=True)
class MusicWindow:
    """Selected music section with provenance and confidence."""

    start_s: float
    end_s: float
    source: str  # "YouTube Most Replayed" | "Audio Energy Peak" | "Manual"
    confidence: float  # 0.0 .. 1.0


def select_heatmap_window(
    heatmap: Sequence[dict[str, Any]] | None,
    duration_s: float,
    video_duration_s: float,
) -> MusicWindow | None:
    """Slide a ``duration_s`` window over YouTube heatmap data and pick peak average.

    Ignores the first and last 8 seconds when ``video_duration_s > 60`` to avoid
    intros and end-screen cards.
    """
    if not heatmap or duration_s <= 0 or video_duration_s <= 0:
        return None

    win_len = min(float(duration_s), float(video_duration_s))
    edge_skip = 8.0 if video_duration_s > 60.0 and (video_duration_s - 16.0) >= win_len else 0.0
    min_start = edge_skip
    max_start = max(min_start, video_duration_s - edge_skip - win_len)

    # Sample timeline on a 0.5s grid for smooth sliding window evaluation
    step = 0.5
    grid_len = max(1, int(np.ceil(video_duration_s / step)))
    values = np.zeros(grid_len, dtype=np.float64)
    for bucket in heatmap:
        try:
            b_start = float(bucket.get("start_time", 0.0))
            b_end = float(bucket.get("end_time", b_start))
            b_val = float(bucket.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        i0 = max(0, int(np.floor(b_start / step)))
        i1 = min(grid_len, int(np.ceil(b_end / step)))
        if i1 > i0:
            values[i0:i1] = np.maximum(values[i0:i1], b_val)

    if float(np.max(values)) <= 0.0:
        return None

    win_bins = max(1, int(round(win_len / step)))
    if win_bins >= grid_len:
        avg_val = float(np.mean(values))
        return MusicWindow(0.0, win_len, "YouTube Most Replayed", min(1.0, max(0.2, avg_val)))

    cumsum = np.concatenate(([0.0], np.cumsum(values)))
    lo_idx = max(0, int(np.floor(min_start / step)))
    hi_idx = min(grid_len - win_bins, int(np.floor(max_start / step)))
    if hi_idx < lo_idx:
        hi_idx = lo_idx

    best_idx = lo_idx
    best_avg = -1.0
    all_avgs: list[float] = []
    for idx in range(lo_idx, hi_idx + 1):
        avg = float((cumsum[idx + win_bins] - cumsum[idx]) / win_bins)
        all_avgs.append(avg)
        if avg > best_avg:
            best_avg = avg
            best_idx = idx

    med = float(np.median(all_avgs)) if all_avgs else 0.0
    peak_ratio = (best_avg - med) / max(1e-6, best_avg)
    confidence = float(np.clip(0.55 + 0.45 * peak_ratio, 0.3, 0.99))

    start_s = round(best_idx * step, 2)
    end_s = round(min(video_duration_s, start_s + win_len), 2)
    return MusicWindow(
        start_s=start_s,
        end_s=end_s,
        source="YouTube Most Replayed",
        confidence=confidence,
    )


def decode_audio_mono_16k(
    audio_path: Path,
    start_s: float = 0.0,
    duration_s: float | None = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Stream-decode audio via FFmpeg pipe to mono float32 numpy array."""
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    if duration_s is not None and duration_s > 0:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    cmd.extend([
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ])
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg audio decode failed: {err}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return samples, sample_rate


def compute_audio_energy_and_onsets(
    samples: np.ndarray,
    sr: int = AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1-second RMS energy and 1-second spectral-flux onset density."""
    if samples.size == 0:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)

    n_secs = max(1, int(np.floor(len(samples) / sr)))
    trimmed = samples[: n_secs * sr]
    if trimmed.size == 0:
        rms = np.array([float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))], dtype=np.float64)
        return rms, np.zeros(1, dtype=np.float64)

    blocks = trimmed.reshape(n_secs, sr).astype(np.float64)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))

    # Spectral flux via STFT
    nperseg = min(512, len(samples))
    noverlap = nperseg // 2
    _, times, zxx = signal.stft(samples, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx)
    diff = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
    flux = np.sum(diff, axis=0)

    # Peak-pick onset events on the flux curve
    if flux.size > 4 and float(np.std(flux)) > 1e-8:
        thresh = float(np.mean(flux) + 0.75 * np.std(flux))
        hop_s = float(times[1] - times[0]) if len(times) > 1 else (nperseg - noverlap) / sr
        min_dist = max(1, int(round(0.15 / max(1e-4, hop_s))))
        peaks, _ = signal.find_peaks(flux, height=thresh, distance=min_dist)
        onset_density = np.zeros(n_secs, dtype=np.float64)
        for p_idx in peaks:
            sec_idx = min(n_secs - 1, int(np.floor(times[p_idx])))
            onset_density[sec_idx] += 1.0
    else:
        onset_density = np.zeros(n_secs, dtype=np.float64)

    return rms, onset_density


def select_audio_energy_window(
    samples: np.ndarray,
    sr: int,
    duration_s: float,
    video_duration_s: float | None = None,
) -> MusicWindow:
    """Pick the ``duration_s`` window with highest sustained RMS + onset density.

    Skips the first/last 10 seconds when ``video_duration_s > 60``.
    """
    rms, onsets = compute_audio_energy_and_onsets(samples, sr)
    n_secs = len(rms)
    total_dur = float(video_duration_s) if video_duration_s else float(n_secs)
    win_secs = max(1, min(n_secs, int(round(duration_s))))

    if n_secs <= win_secs:
        return MusicWindow(0.0, float(min(total_dur, duration_s)), "Audio Energy Peak", 0.5)

    def _norm(arr: np.ndarray) -> np.ndarray:
        hi = float(np.percentile(arr, 98)) if arr.size else 1.0
        lo = float(np.min(arr)) if arr.size else 0.0
        if hi - lo <= 1e-9:
            return np.zeros_like(arr)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    rms_n = _norm(rms)
    onsets_n = _norm(onsets)
    # Combined 1s score: sustained RMS (70%) + onset energy (30%)
    score_1s = 0.70 * rms_n + 0.30 * onsets_n

    edge_skip = 10 if total_dur > 60.0 and (n_secs - 20) >= win_secs else 0
    lo_sec = edge_skip
    hi_sec = max(lo_sec, n_secs - edge_skip - win_secs)

    best_start = lo_sec
    best_score = -1.0
    window_scores: list[float] = []

    for s in range(lo_sec, hi_sec + 1):
        seg = score_1s[s : s + win_secs]
        # Reward high mean AND low silent-gap variance (sustained energy)
        mean_e = float(np.mean(seg))
        p20_e = float(np.percentile(seg, 20))
        val = 0.75 * mean_e + 0.25 * p20_e
        window_scores.append(val)
        if val > best_score:
            best_score = val
            best_start = s

    med = float(np.median(window_scores)) if window_scores else 0.0
    margin = (best_score - med) / max(1e-6, best_score)
    confidence = float(np.clip(0.45 + 0.50 * margin, 0.25, 0.95))
    return MusicWindow(
        start_s=float(best_start),
        end_s=float(min(total_dur, best_start + duration_s)),
        source="Audio Energy Peak",
        confidence=confidence,
    )


def detect_beats_in_window(
    samples: np.ndarray,
    sr: int = AUDIO_SAMPLE_RATE,
    offset_s: float = 0.0,
) -> np.ndarray:
    """Detect beat timestamps (seconds) in an audio array using spectral-flux peaks."""
    if samples.size < sr // 2:
        return np.array([], dtype=np.float64)

    nperseg = 512
    noverlap = 256
    _, times, zxx = signal.stft(samples, fs=sr, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx)
    flux = np.sum(np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1])), axis=0)
    if flux.size < 8 or float(np.std(flux)) <= 1e-8:
        return np.array([], dtype=np.float64)

    # Smooth slightly with 3-tap Hann window
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth_flux = np.convolve(flux, kernel, mode="same")
    hop_s = float(times[1] - times[0]) if len(times) > 1 else (nperseg - noverlap) / sr
    min_beat_dist = max(1, int(round(0.32 / max(1e-4, hop_s))))  # <= ~187 BPM
    prominence = max(1e-6, float(np.std(smooth_flux) * 0.6))
    peaks, _ = signal.find_peaks(smooth_flux, distance=min_beat_dist, prominence=prominence)
    return times[peaks] + float(offset_s)


def snap_start_to_lyric_or_beat(
    start_s: float,
    beats_s: Sequence[float] | np.ndarray,
    lyric_starts_s: Sequence[float] | None = None,
    max_delta_s: float = 1.5,
) -> float:
    """Snap a window start time to the nearest lyric start or beat within ±1.5s."""
    if lyric_starts_s:
        candidates = [float(t) for t in lyric_starts_s if abs(float(t) - start_s) <= max_delta_s]
        if candidates:
            return min(candidates, key=lambda t: abs(t - start_s))

    beats_arr = np.asarray(beats_s, dtype=np.float64)
    if beats_arr.size > 0:
        diffs = np.abs(beats_arr - start_s)
        idx = int(np.argmin(diffs))
        if float(diffs[idx]) <= max_delta_s:
            return round(float(beats_arr[idx]), 3)

    return round(float(start_s), 3)


def snap_cut_to_beat(
    cut_s: float,
    beats_s: Sequence[float] | np.ndarray,
    tolerance_s: float = 0.15,
) -> float:
    """Snap a cut offset to the nearest beat within ±0.15s."""
    beats_arr = np.asarray(beats_s, dtype=np.float64)
    if beats_arr.size == 0:
        return round(float(cut_s), 3)
    diffs = np.abs(beats_arr - cut_s)
    idx = int(np.argmin(diffs))
    if float(diffs[idx]) <= tolerance_s:
        return round(float(beats_arr[idx]), 3)
    return round(float(cut_s), 3)
