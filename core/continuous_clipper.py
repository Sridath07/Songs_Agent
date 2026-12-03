"""Dedicated continuous famous-section song clipper with flowing subtitles."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from config.constants import (
    MIN_SOURCE_HEIGHT,
    VIDEO_FADE_IN_S,
    VIDEO_FADE_OUT_S,
    YOUTUBE_OUTPUT_DIR,
)
from core.beat_utils import MusicWindow
from core.captions import generate_youtube_caption_text, record_history_entry
from core.ffmpeg_utils import (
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
from core.subtitles import (
    LyricBlock,
    SubtitleStyleName,
    align_blocks_to_whisper_words,
    generate_ass_file,
    import_youtube_captions,
    parse_lyric_blocks,
    shift_lyric_timings,
    slice_captions_for_window,
    transcribe_words_faster_whisper,
)
from core.youtube_clipper import (
    YouTubeMetadata,
    YouTubeRenderResult,
    download_audio_for_analysis,
    download_hq_range,
    extract_youtube_info,
    find_candidate_windows,
)

logger = logging.getLogger("meherr_reel_studio.continuous_clipper")


@dataclass(slots=True)
class ContinuousClipConfig:
    """Configuration for cutting the continuous famous 30s part of a song."""

    url: str
    duration_s: float = 30.0
    manual_music_start_s: float | None = None
    song_name: str = ""
    hook_text: str = ""
    auto_subtitles: bool = True
    subtitle_style: SubtitleStyleName = "Floating"
    subtitle_sync_offset_s: float = 0.0
    lyrics_blocks: list[LyricBlock] = field(default_factory=list)
    lyrics_text: str = ""
    ass_path: Path | None = None
    use_whisper: bool = False
    save_reference: bool = False
    output_dir: Path = YOUTUBE_OUTPUT_DIR
    dry_run: bool = False


def find_famous_song_window(
    metadata: YouTubeMetadata,
    duration_s: float,
    job_dir: Path,
    manual_start_s: float | None = None,
    raw_captions: Sequence[LyricBlock] | None = None,
) -> MusicWindow:
    """Locate the famous continuous section using the top-ranked candidate window."""
    lyric_starts = [b.start_s for b in raw_captions] if raw_captions else None
    skip_audio = bool(metadata.heatmap and lyric_starts)
    cands = find_candidate_windows(
        metadata=metadata,
        duration_s=duration_s,
        job_dir=job_dir,
        manual_start_s=manual_start_s,
        lyric_starts_s=lyric_starts,
        top_k=5,
        download_audio=not skip_audio,
    )
    return cands[0].to_music_window()


def prepare_flowing_subtitles_for_window(
    config: ContinuousClipConfig,
    music_window: MusicWindow,
    raw_yt_captions: Sequence[LyricBlock],
    job_dir: Path,
) -> tuple[str | None, list[LyricBlock]]:
    """Resolve, slice/align, and generate a flowing ``.ass`` subtitle file for the clip."""
    if config.ass_path and Path(config.ass_path).is_file():
        shutil.copy2(config.ass_path, job_dir / "subtitles.ass")
        return "subtitles.ass", list(config.lyrics_blocks)

    clip_dur = max(1.0, music_window.end_s - music_window.start_s)
    blocks: list[LyricBlock] = []

    if config.lyrics_blocks:
        max_end = max(b.end_s for b in config.lyrics_blocks)
        if max_end > clip_dur + 2.0:
            blocks = slice_captions_for_window(config.lyrics_blocks, music_window.start_s, music_window.end_s)
        else:
            blocks = list(config.lyrics_blocks)
    elif config.lyrics_text.strip():
        parsed = parse_lyric_blocks(config.lyrics_text, default_duration_s=clip_dur)
        max_end = max((b.end_s for b in parsed), default=0.0)
        if max_end > clip_dur + 2.0:
            blocks = slice_captions_for_window(parsed, music_window.start_s, music_window.end_s)
        else:
            blocks = parsed
    elif config.auto_subtitles and raw_yt_captions:
        blocks = slice_captions_for_window(raw_yt_captions, music_window.start_s, music_window.end_s)

    if config.use_whisper and blocks:
        try:
            aud = download_audio_for_analysis(
                config.url,
                job_dir / "wh_aud",
                start_s=music_window.start_s,
                end_s=music_window.end_s,
            )
            words = transcribe_words_faster_whisper(aud)
            blocks = align_blocks_to_whisper_words(blocks, words, window_start_s=0.0, total_duration_s=clip_dur)
        except ImportError as exc:
            logger.warning("%s", exc)
    elif config.auto_subtitles and not blocks and config.use_whisper:
        try:
            aud = download_audio_for_analysis(
                config.url,
                job_dir / "wh_aud",
                start_s=music_window.start_s,
                end_s=music_window.end_s,
            )
            words = transcribe_words_faster_whisper(aud)
            # Group whisper words into 4-6 word flowing phrases
            phrase: list[str] = []
            p_start = 0.0
            for idx, w in enumerate(words):
                if not phrase:
                    p_start = max(0.0, w.start_s)
                phrase.append(w.word)
                if len(phrase) >= 5 or idx == len(words) - 1:
                    blocks.append(
                        LyricBlock(
                            index=len(blocks),
                            telugu=" ".join(phrase),
                            start_s=round(p_start, 2),
                            end_s=round(min(clip_dur, max(p_start + 0.8, w.end_s)), 2),
                        )
                    )
                    phrase = []
        except ImportError:
            pass

    if not blocks:
        return None, []

    if abs(config.subtitle_sync_offset_s) > 1e-6:
        blocks = shift_lyric_timings(blocks, config.subtitle_sync_offset_s)

    ass_dest = job_dir / "subtitles.ass"
    generate_ass_file(blocks, ass_dest, style=config.subtitle_style)
    return "subtitles.ass", blocks


def render_famous_continuous_reel(
    config: ContinuousClipConfig,
    preset: dict[str, Any] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> YouTubeRenderResult:
    """Extract the continuous famous 30s section of a song with flowing subtitles."""
    active_preset = dict(preset) if preset is not None else load_filter_preset()

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(max(0.0, min(1.0, frac)), msg)

    _report(0.05, "Extracting YouTube metadata...")
    if config.dry_run:
        metadata = YouTubeMetadata(
            url=config.url,
            video_id="dryrun",
            title=config.song_name or "DryRun_Continuous_Famous",
            channel="CLI",
            duration_s=240.0,
            max_height=1080,
        )
        raw_captions: list[LyricBlock] = []
    else:
        metadata = extract_youtube_info(config.url)
        raw_captions = (
            import_youtube_captions(config.url)
            if (config.auto_subtitles and not config.lyrics_blocks and not config.lyrics_text.strip() and not config.ass_path)
            else []
        )

    title_stem = sanitize_filename(metadata.title)
    out_dir = Path(config.output_dir)
    if not config.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    dur_int = int(round(config.duration_s))
    video_out = out_dir / f"{title_stem}_famous_{dur_int}s.mp4"
    cover_out = out_dir / f"{title_stem}_famous_{dur_int}s_cover.jpg"
    caption_out = out_dir / f"{title_stem}_caption.txt"
    ref_out: Path | None = None

    with job_temp_dir("yt_famous") as job_dir:
        _report(0.18, "Locating famous continuous song window...")
        if config.dry_run:
            s0 = config.manual_music_start_s if config.manual_music_start_s is not None else 60.0
            music_win = MusicWindow(s0, s0 + config.duration_s, "YouTube Most Replayed", 0.9)
        else:
            music_win = find_famous_song_window(
                metadata=metadata,
                duration_s=config.duration_s,
                job_dir=job_dir,
                manual_start_s=config.manual_music_start_s,
                raw_captions=raw_captions,
            )

        pad = 1.5
        dl_start = max(0.0, music_win.start_s - pad)
        dl_end = min(metadata.duration_s or (music_win.end_s + pad), music_win.end_s + pad)
        trim_offset = music_win.start_s - dl_start
        actual_dur = max(1.0, music_win.end_s - music_win.start_s)

        _report(0.26, "Preparing flowing subtitles...")
        ass_rel, _ = prepare_flowing_subtitles_for_window(config, music_win, raw_captions, job_dir)

        if config.dry_run:
            spec = build_filter_graph(
                active_preset,
                mode="youtube",
                options={
                    "src_width": 1920,
                    "src_height": max(MIN_SOURCE_HEIGHT, metadata.max_height or 1080),
                    "duration_s": actual_dur,
                    "pre_filter": f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS",
                    "hook_text": config.hook_text,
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
                "hq_famous_range.mp4",
                *[a for sub in spec.extra_inputs for a in sub],
                "-filter_complex",
                spec.filter_complex,
                "-map",
                spec.output_label,
                "-an",
                *get_video_encoder_args(),
                "famous_out.mp4",
            ]
            run_ffmpeg(cmd, cwd=job_dir, total_duration_s=actual_dur, dry_run=True)
            return YouTubeRenderResult(
                video_path=video_out,
                cover_path=cover_out,
                caption_path=caption_out,
                music_window=music_win,
                low_res_warning=bool(metadata.max_height and metadata.max_height < MIN_SOURCE_HEIGHT),
                actual_source_height=metadata.max_height,
                ffmpeg_command=format_command_for_display(cmd),
                filter_graph=spec.filter_complex,
                dry_run=True,
            )

        _report(0.35, "Downloading >=1080p continuous range...")
        hq_file, actual_h, low_res = download_hq_range(
            config.url, dl_start, dl_end, job_dir / "hq_famous_range"
        )
        hq_info = probe_media(hq_file)

        spec = build_filter_graph(
            active_preset,
            mode="youtube",
            options={
                "job_dir": job_dir,
                "src_width": hq_info.width or 1920,
                "src_height": hq_info.height or 1080,
                "duration_s": actual_dur,
                "pre_filter": f"trim=start={trim_offset:.3f}:duration={actual_dur:.3f},setpts=PTS-STARTPTS",
                "hook_text": config.hook_text,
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
            "famous_out.mp4",
        ]
        _report(0.50, "Applying Signature Filter & flowing subtitles...")
        run_ffmpeg(
            cmd,
            cwd=job_dir,
            total_duration_s=actual_dur,
            progress_cb=lambda f, m: _report(0.50 + f * 0.38, m),
        )
        shutil.copy2(job_dir / "famous_out.mp4", video_out)

        if config.save_reference:
            ref_audio = download_audio_for_analysis(
                config.url, job_dir / "ref_aud", start_s=music_win.start_s, end_s=music_win.end_s
            )
            ref_out = out_dir / f"{title_stem}_famous_{dur_int}s_REFERENCE_DO_NOT_UPLOAD.mp4"
            ref_cmd = [
                "ffmpeg",
                "-hide_banner",
                "-y",
                "-i",
                "famous_out.mp4",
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
            run_ffmpeg(ref_cmd, cwd=job_dir)
            shutil.copy2(job_dir / "ref_out.mp4", ref_out)

    _report(0.92, "Extracting cover & captions...")
    extract_best_cover_frame(video_out, cover_out, min_time_s=1.0)
    caption_txt = generate_youtube_caption_text(
        title=metadata.title,
        song_name=config.song_name or metadata.title,
        music_start_s=music_win.start_s,
        music_end_s=music_win.end_s,
        music_source=music_win.source,
        confidence=music_win.confidence,
        hook_text=config.hook_text,
    )
    caption_out.write_text(caption_txt, encoding="utf-8")

    record_history_entry(
        {
            "kind": "youtube_continuous_famous",
            "title": metadata.title,
            "video_path": str(video_out),
            "cover_path": str(cover_out),
            "caption_path": str(caption_out),
            "duration_s": round(actual_dur, 2),
            "look": active_preset.get("active_look", "Meherr Dark (Default)"),
        }
    )

    _report(1.0, "Famous Continuous Reel ready!")
    return YouTubeRenderResult(
        video_path=video_out,
        cover_path=cover_out,
        caption_path=caption_out,
        music_window=music_win,
        low_res_warning=low_res,
        actual_source_height=actual_h,
        reference_path=ref_out,
        ffmpeg_command=format_command_for_display(cmd),
        filter_graph=spec.filter_complex,
    )
