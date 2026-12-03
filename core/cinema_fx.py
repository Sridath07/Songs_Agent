"""Optional cinema/velocity FX module (character zoom, sudden slow-mo, reverb).

Kept strictly opt-in so the core pipeline is unaffected unless the user
explicitly enables ``char_zoom``, ``slowmo``, or ``reverb``.
"""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path
from typing import Any, Sequence

from config.constants import REEL_FPS

logger = logging.getLogger("meherr_reel_studio.cinema_fx")


def detect_subject_center(video_path: Path, sample_count: int = 6) -> tuple[float, float]:
    """Estimate smoothed normalized subject center ``(cx_norm, cy_norm)`` in ``[0..1]``.

    Uses OpenCV Haar face detection on a few sampled frames if ``cv2`` is available;
    falls back cleanly to ``(0.5, 0.42)`` otherwise.
    """
    default_center = (0.5, 0.42)
    if not video_path.is_file():
        return default_center

    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
    except ImportError:
        return default_center

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        return default_center

    sample_w, sample_h = 320, 180
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path.resolve()),
        "-vf",
        f"fps=0.5,scale={sample_w}:{sample_h}:flags=fast_bilinear",
        "-frames:v",
        str(max(1, int(sample_count))),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False, timeout=20)
        if proc.returncode != 0 or not proc.stdout:
            return default_center
        frame_bytes = sample_w * sample_h * 3
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames <= 0:
            return default_center

        detector = cv2.CascadeClassifier(str(cascade_path))
        buf = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
        frames = buf.reshape(n_frames, sample_h, sample_w, 3)

        xs: list[float] = []
        ys: list[float] = []
        for idx in range(n_frames):
            gray = cv2.cvtColor(frames[idx], cv2.COLOR_RGB2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20))
            if len(faces) > 0:
                # Pick largest face
                fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                xs.append((fx + fw * 0.5) / sample_w)
                ys.append((fy + fh * 0.45) / sample_h)

        if not xs:
            return default_center

        cx = max(0.28, min(0.72, float(np.median(xs))))
        cy = max(0.24, min(0.68, float(np.median(ys))))
        return round(cx, 3), round(cy, 3)
    except Exception as exc:
        logger.debug("Subject center detection fallback (%s)", exc)
        return default_center


def build_char_zoom_filter(
    out_w: int,
    out_h: int,
    duration_s: float,
    cx_norm: float = 0.5,
    cy_norm: float = 0.42,
    max_zoom: float = 1.16,
) -> str:
    """Build an FFmpeg per-frame zoom-in / zoom-out filter centered on ``(cx_norm, cy_norm)``."""
    dur = max(2.0, float(duration_s))
    # Smooth push-in and pull-back wave (~2 cycles across the clip)
    cycles = max(1.0, round(dur / 8.0))
    amp = max(0.04, min(0.25, float(max_zoom) - 1.0))
    zoom_expr = f"1+{amp:.3f}*0.5*(1-cos(2*PI*{cycles:.1f}*t/{dur:.2f}))"
    cx = max(0.25, min(0.75, float(cx_norm)))
    cy = max(0.20, min(0.75, float(cy_norm)))
    x_expr = f"max(0,min(iw-{out_w},(iw-{out_w})*{cx:.3f}))"
    y_expr = f"max(0,min(ih-{out_h},(ih-{out_h})*{cy:.3f}))"
    return (
        f"scale=w='trunc(iw*({zoom_expr})/2)*2':h='trunc(ih*({zoom_expr})/2)*2':"
        f"eval=frame:flags=bilinear,"
        f"crop={out_w}:{out_h}:x='{x_expr}':y='{y_expr}'"
    )


def pick_slowmo_window(
    duration_s: float,
    beat_times_s: Sequence[float] | None = None,
    slow_dur_s: float = 1.4,
    factor: float = 0.5,
) -> tuple[float, float, float] | None:
    """Pick a source window ``(s0, s1, factor)`` for sudden slow-motion, or ``None`` if too short."""
    dur = float(duration_s)
    if dur < 4.5:
        return None
    target_mid = dur * 0.48
    s0 = max(1.2, min(dur - slow_dur_s - 1.2, target_mid - slow_dur_s * 0.5))
    if beat_times_s:
        candidates = [float(b) for b in beat_times_s if 1.2 <= float(b) <= dur - slow_dur_s - 1.2]
        if candidates:
            s0 = min(candidates, key=lambda b: abs(b - target_mid))
    s1 = min(dur - 0.8, s0 + slow_dur_s)
    if s1 - s0 < 0.6:
        return None
    return round(s0, 3), round(s1, 3), float(factor)


def remap_time_for_slowmo(t: float, s0: float, s1: float, factor: float = 0.5) -> float:
    """Map a source timestamp ``t`` onto the slow-motion-warped timeline."""
    if t <= s0:
        return t
    if t <= s1:
        return s0 + (t - s0) / max(0.1, factor)
    return s0 + (s1 - s0) / max(0.1, factor) + (t - s1)


def remap_blocks_for_slowmo(blocks: Sequence[Any], s0: float, s1: float, factor: float = 0.5) -> list[Any]:
    """Shift subtitle ``LyricBlock`` / ``WordTiming`` timestamps to match slow-motion output."""
    out: list[Any] = []
    for blk in blocks:
        blk.start_s = round(remap_time_for_slowmo(float(blk.start_s), s0, s1, factor), 3)
        blk.end_s = round(max(blk.start_s + 0.1, remap_time_for_slowmo(float(blk.end_s), s0, s1, factor)), 3)
        for w in getattr(blk, "words", None) or []:
            w.start_s = round(remap_time_for_slowmo(float(w.start_s), s0, s1, factor), 3)
            w.end_s = round(max(w.start_s + 0.04, remap_time_for_slowmo(float(w.end_s), s0, s1, factor)), 3)
        out.append(blk)
    return out


def build_slowmo_pre_filter(
    trim_offset: float,
    actual_dur: float,
    s0: float,
    s1: float,
    factor: float = 0.5,
    fps: int = REEL_FPS,
) -> tuple[str, float]:
    """Build an FFmpeg pre-filter that trims ``[trim_offset, trim_offset+actual_dur]`` and applies slow-mo."""
    s0_c = max(0.2, min(actual_dur - 0.8, s0))
    s1_c = max(s0_c + 0.4, min(actual_dur - 0.2, s1))
    extra_dur = (s1_c - s0_c) * (1.0 / max(0.1, factor) - 1.0)
    new_dur = actual_dur + extra_dur
    chain = (
        f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS,"
        f"split=3[sm_a][sm_b][sm_c];"
        f"[sm_a]trim=0:{s0_c:.3f},setpts=PTS-STARTPTS[sm_va];"
        f"[sm_b]trim={s0_c:.3f}:{s1_c:.3f},setpts=(PTS-STARTPTS)/{factor:.3f},"
        f"minterpolate=fps={fps}:mi_mode=blend[sm_vb];"
        f"[sm_c]trim={s1_c:.3f}:{actual_dur:.3f},setpts=PTS-STARTPTS[sm_vc];"
        f"[sm_va][sm_vb][sm_vc]concat=n=3:v=1:a=0,fps={fps}"
    )
    return chain, round(new_dur, 3)


def build_reverb_audio_filter(
    trim_offset: float,
    duration_s: float,
    out_duration_s: float | None = None,
) -> str:
    """Build an atmospheric reverb + gentle warmth filter for optional audio-enabled exports."""
    base = (
        f"atrim=start={trim_offset:.3f}:duration={duration_s:.3f},asetpts=PTS-STARTPTS,"
        f"lowpass=f=7200,aecho=0.8:0.86:55|110:0.32|0.22"
    )
    if out_duration_s is not None and out_duration_s > duration_s + 0.05:
        ratio = max(0.5, min(1.0, duration_s / out_duration_s))
        base += f",atempo={ratio:.4f}"
    return base
