"""Phase 2 tests: ranked continuous window finder, beat/phrase snapping, and continuous render."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config.constants import TMP_ROOT
from core.beat_utils import (
    AUDIO_SAMPLE_RATE,
    detect_beats_in_window,
    select_audio_energy_window,
    select_heatmap_window,
    snap_cut_to_beat,
    snap_start_to_lyric_or_beat,
)
from core.youtube_clipper import (
    WindowCandidate,
    rank_candidate_windows,
    render_continuous_reel,
)


def test_select_heatmap_window_avoids_edges() -> None:
    heatmap = [
        {"start_time": 0, "end_time": 10, "value": 1.0},  # edge intro should be skipped (>60s)
        {"start_time": 40, "end_time": 70, "value": 0.85},
        {"start_time": 110, "end_time": 120, "value": 1.0},  # edge outro should be skipped
    ]
    win = select_heatmap_window(heatmap, duration_s=30.0, video_duration_s=120.0)
    assert win is not None
    assert win.source == "YouTube Most Replayed"
    assert 38.0 <= win.start_s <= 42.0
    assert abs((win.end_s - win.start_s) - 30.0) < 0.01


def test_select_audio_energy_window_and_beats() -> None:
    sr = AUDIO_SAMPLE_RATE
    dur = 90
    t = np.linspace(0, dur, dur * sr, endpoint=False, dtype=np.float32)
    audio = np.random.default_rng(42).normal(0, 0.01, size=dur * sr).astype(np.float32)
    # Loud rhythmic section from 40s to 70s with 120 BPM impulses (0.5s apart)
    s0, s1 = 40 * sr, 70 * sr
    audio[s0:s1] += 0.25 * np.sin(2 * np.pi * 220 * t[s0:s1])
    for beat_sec in np.arange(40.0, 70.0, 0.5):
        idx = int(beat_sec * sr)
        audio[idx : idx + 400] += 0.7

    win = select_audio_energy_window(audio, sr, duration_s=30.0, video_duration_s=90.0)
    assert win.source == "Audio Energy Peak"
    assert 37.0 <= win.start_s <= 43.0

    beats = detect_beats_in_window(audio[s0:s1], sr, offset_s=40.0)
    assert len(beats) >= 20
    assert snap_cut_to_beat(10.08, [10.0, 10.5], tolerance_s=0.15) == 10.0
    assert snap_cut_to_beat(10.25, [10.0, 10.5], tolerance_s=0.15) == 10.25
    assert snap_start_to_lyric_or_beat(40.8, beats, lyric_starts_s=[41.2], max_delta_s=1.5) == 41.2


def test_rank_windows_heatmap_penalty_overlap_and_snapping() -> None:
    # 240s video with intro spike at 10-35s (not clearly dominant) and chorus at 95-125s
    heatmap = [
        {"start_time": 0, "end_time": 8, "value": 0.99},  # ignored edge
        {"start_time": 10, "end_time": 35, "value": 0.78},  # within first 15% (0..36s) -> penalized
        {"start_time": 60, "end_time": 90, "value": 0.55},
        {"start_time": 95, "end_time": 125, "value": 0.80},  # real peak
        {"start_time": 140, "end_time": 170, "value": 0.68},
        {"start_time": 185, "end_time": 215, "value": 0.62},
        {"start_time": 232, "end_time": 240, "value": 0.99},  # ignored edge
    ]
    sr = AUDIO_SAMPLE_RATE
    dur = 240
    rng = np.random.default_rng(7)
    audio = rng.normal(0, 0.01, size=dur * sr).astype(np.float32)
    t = np.linspace(0, dur, dur * sr, endpoint=False, dtype=np.float32)
    for seg_start, seg_end, amp in [(60, 90, 0.12), (95, 125, 0.30), (140, 170, 0.20), (185, 215, 0.16)]:
        i0, i1 = seg_start * sr, seg_end * sr
        audio[i0:i1] += amp * np.sin(2 * np.pi * 220 * t[i0:i1])
        for b in np.arange(seg_start, seg_end, 0.5):
            bi = int(b * sr)
            audio[bi : bi + 300] += amp

    cands = rank_candidate_windows(
        duration_s=30.0,
        video_duration_s=240.0,
        heatmap=heatmap,
        samples=audio,
        sr=sr,
        top_k=5,
    )
    assert len(cands) == 5
    assert cands[0].source == "Heatmap + Audio"
    assert 92.0 <= cands[0].start_s <= 98.0
    # Verify every window stays within 29.5-30.5s and <=50% pairwise overlap
    for i, c in enumerate(cands):
        assert 29.5 <= c.duration_s <= 30.5
        for j in range(i):
            prev = cands[j]
            ov = max(0.0, min(c.end_s, prev.end_s) - max(c.start_s, prev.start_s))
            denom = min(c.duration_s, prev.duration_s)
            assert (ov / denom) <= 0.51  # allow tiny tolerance after ±1.5s snap


def test_continuous_reel_dry_run_with_fades(tmp_path: Path) -> None:
    dry = render_continuous_reel(
        url="https://www.youtube.com/watch?v=test",
        duration_s=30.0,
        manual_music_start_s=45.0,
        hook_text="Dark frames only",
        output_dir=tmp_path / "dry_yt",
        dry_run=True,
    )
    assert dry.dry_run is True
    assert "-an" in dry.ffmpeg_command
    assert "noise=alls=16" in dry.filter_graph
    assert "fade=t=in:st=0:d=0.150" in dry.filter_graph
    assert "fade=t=out:" in dry.filter_graph
    assert not (tmp_path / "dry_yt").exists()
    assert [p for p in TMP_ROOT.iterdir() if p.is_dir()] == [] if TMP_ROOT.exists() else True
