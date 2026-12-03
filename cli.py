"""Command-line interface for meherr-reel-studio."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from config.constants import READY_TO_POST_ROOT, SILENT_OUTPUT_DIR
from core.ffmpeg_utils import (
    apply_look_variant,
    detect_nvenc,
    job_temp_dir,
    load_filter_preset,
    parse_timestamp,
)
from core.pipeline import run_one_tap
from core.silent_builder import SilentReelConfig, build_silent_reel
from core.subtitles import (
    align_blocks_to_whisper_words,
    check_telugu_ass_shaping,
    generate_ass_file,
    parse_lyric_blocks,
    shift_lyric_timings,
    transcribe_words_faster_whisper,
)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _cli_progress(frac: float, msg: str) -> None:
    pct = int(round(max(0.0, min(1.0, frac)) * 100))
    bar_len = 24
    filled = int(round(bar_len * max(0.0, min(1.0, frac))))
    bar = "#" * filled + "-" * (bar_len - filled)
    sys.stderr.write(f"\r[{bar}] {pct:3d}% {msg[:52]:<52}")
    sys.stderr.flush()
    if frac >= 1.0:
        sys.stderr.write("\n")


def _prepare_ass_from_file(
    lyrics_path: Path | None,
    job_dir: Path,
    duration_s: float,
    sub_style: str,
    sub_offset_s: float,
    audio_for_whisper: Path | None = None,
    use_whisper: bool = False,
) -> tuple[Path | None, list[float]]:
    if lyrics_path is None:
        return None, []
    if not lyrics_path.is_file():
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_path}")

    raw = lyrics_path.read_text(encoding="utf-8")
    blocks = parse_lyric_blocks(raw, default_duration_s=duration_s)
    if not blocks:
        return None, []

    if use_whisper and audio_for_whisper is not None and audio_for_whisper.is_file():
        try:
            words = transcribe_words_faster_whisper(audio_for_whisper)
            blocks = align_blocks_to_whisper_words(blocks, words, total_duration_s=duration_s)
        except ImportError as exc:
            logging.warning("%s", exc)

    if abs(sub_offset_s) > 1e-6:
        blocks = shift_lyric_timings(blocks, sub_offset_s)

    ass_out = job_dir / "cli_subtitles.ass"
    generate_ass_file(blocks, ass_out, style=sub_style)  # type: ignore[arg-type]
    return ass_out, [b.start_s for b in blocks]


def _resolve_variant_presets(base_preset: dict[str, Any], variants: int, look_name: str | None) -> list[dict[str, Any]]:
    if look_name:
        base_preset = apply_look_variant(base_preset, look_name)

    count = max(1, int(variants))
    if count == 1:
        return [base_preset]

    look_names = list((base_preset.get("looks") or {}).keys())
    selected: list[dict[str, Any]] = [base_preset]
    for name in look_names:
        if len(selected) >= count:
            break
        if name != base_preset.get("active_look"):
            selected.append(apply_look_variant(base_preset, name))
    return selected[:count]


def _handle_clip(args: argparse.Namespace) -> int:
    preset = load_filter_preset()
    if args.smart_crop:
        preset["smart_crop"] = True

    overrides: dict[str, Any] = {
        "duration": int(args.duration),
        "option": int(args.option),
        "nohook": bool(args.no_hook),
        "dry_run": bool(args.dry_run),
        "preset": preset,
    }
    if args.start:
        overrides["start"] = args.start
    if args.song:
        overrides["song_name"] = args.song
    if args.hook:
        overrides["hook_text"] = args.hook
    if args.look:
        overrides["look"] = args.look
    if args.backdrop:
        overrides["backdrop"] = args.backdrop
    if args.grain is not None:
        overrides["grain"] = int(args.grain)
    if args.loop:
        overrides["loop"] = True
    if args.subs is not None:
        overrides["subs"] = bool(args.subs)
    if args.force_subs:
        overrides["subs"] = True
        overrides["force_subs"] = True
    if args.lyrics:
        lyr_path = Path(args.lyrics)
        if not lyr_path.is_file():
            raise FileNotFoundError(f"Lyrics file not found: {lyr_path}")
        overrides["lyrics_text"] = lyr_path.read_text(encoding="utf-8")
        overrides["subs"] = True
    if args.sub_style:
        overrides["sub_style"] = args.sub_style
    if args.sub_pos:
        overrides["sub_pos"] = args.sub_pos
    if args.sub_offset is not None:
        overrides["sub_offset"] = float(args.sub_offset)
    if args.beat:
        overrides["beat"] = True
    if args.no_title:
        overrides["notitle"] = True
    if args.output_dir:
        overrides["ready_to_post_dir"] = args.output_dir

    def _on_stage(stage: str, frac: float, _msg: str) -> None:
        if not args.dry_run:
            _cli_progress(frac, stage)

    res = run_one_tap(args.url, overrides=overrides, progress_cb=_on_stage)
    if args.dry_run:
        print("\n=== DRY RUN ONE-TAP CONTINUOUS ===")
        print("FFmpeg Command:\n", res.ffmpeg_command)
        print("\nFilter Graph:\n", res.filter_graph)
        return 0

    print(f"Folder:    {res.folder_path}")
    print(f"Reel:      {res.reel_path}")
    print(f"Telegram:  {res.telegram_reel_path or 'skipped (exceeded target MB)'}")
    print(f"Cover:     {res.cover_path}")
    print(f"Caption:   {res.caption_path}")
    print(f"Song:      {res.song}")
    print(
        f"Window:    {res.chosen_window.start_s:.1f}s - {res.chosen_window.end_s:.1f}s "
        f"({res.chosen_window.source}, option {res.option_index}/{len(res.candidates)})"
    )
    print(f"Subtitles: {res.subtitles_status}")
    for w in res.warnings:
        print(f"WARNING: {w}")
    return 0


def _handle_silent(args: argparse.Namespace) -> int:
    preset = load_filter_preset()
    preset["loop_crossfade"] = not args.no_loop
    if args.backdrop:
        preset["backdrop"] = args.backdrop

    quote = args.quote or ""
    if args.quote_file:
        quote = Path(args.quote_file).read_text(encoding="utf-8").strip()
    if not quote.strip():
        raise ValueError("Provide --quote or --quote-file for the Silent Reel Builder.")

    variant_presets = _resolve_variant_presets(preset, args.variants, args.look)
    suggested_start = parse_timestamp(args.music_start) if args.music_start else 0.0

    with job_temp_dir("cli_silent_sub") as sub_tmp:
        ass_path = None
        if args.lyrics:
            ass_path, _ = _prepare_ass_from_file(
                Path(args.lyrics),
                sub_tmp,
                duration_s=float(args.duration),
                sub_style=args.sub_style,
                sub_offset_s=float(args.sub_offset),
            )

        for v_idx, v_preset in enumerate(variant_presets):
            suffix = "" if len(variant_presets) == 1 else f"_{v_preset.get('active_look', v_idx)}"
            cfg = SilentReelConfig(
                media_path=Path(args.media),
                quote=quote,
                author=args.author or "",
                hook_text=args.hook or "",
                song_name=args.song or "",
                song_notes=args.song_notes or "",
                suggested_start_s=float(suggested_start or 0.0),
                duration_s=int(args.duration),
                text_style=args.style,
                position=args.position,
                pan_drift=not args.no_pan,
                save_reference=args.save_reference,
                ass_path=ass_path,
                output_dir=Path(args.output_dir),
                name_prefix=f"{args.name or 'silent'}{suffix}" if args.name or suffix else "",
                dry_run=args.dry_run,
            )
            res = build_silent_reel(
                cfg,
                preset=v_preset,
                progress_cb=None if args.dry_run else _cli_progress,
            )
            if args.dry_run:
                print(f"\n=== DRY RUN SILENT (Variant {v_idx + 1}: {v_preset.get('active_look')}) ===")
                print("FFmpeg Command:\n", res.ffmpeg_command)
                print("\nFilter Graph:\n", res.filter_graph)
            else:
                print(f"Exported: {res.video_path}")
                print(f"Cover:    {res.cover_path}")
                print(f"Caption:  {res.caption_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for ``meherr-reel-studio``."""
    parser = argparse.ArgumentParser(
        prog="meherr-reel-studio",
        description="Meherr Reel Studio CLI: muted 1080x1920 30fps Instagram Reels.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand: clip
    clip_p = sub.add_parser("clip", help="Create a muted continuous Reel from a YouTube URL.")
    clip_p.add_argument("url", help="YouTube video URL.")
    clip_p.add_argument("--duration", type=int, default=30, help="Target reel duration in seconds (default: 30).")
    clip_p.add_argument("--start", "--music-start", dest="start", default="", help="Manual start time (MM:SS or seconds).")
    clip_p.add_argument("--option", type=int, default=1, help="Candidate window rank 1-5 (default: 1).")
    clip_p.add_argument("--no-hook", action="store_true", help="Disable opening hook text.")
    clip_p.add_argument("--dry-run", action="store_true", help="Print final FFmpeg command and filter graph.")
    clip_p.add_argument("--song", default="", help="Song name override for Instagram search hint.")
    clip_p.add_argument("--hook", default="", help="Optional custom opening hook text (max 6 words).")
    clip_p.add_argument("--look", default="", help="Named look from filter_preset.json.")
    clip_p.add_argument("--backdrop", choices=["blur", "solid"], default="")
    clip_p.add_argument("--grain", type=int, default=None, help="Film grain intensity (6-24).")
    clip_p.add_argument("--smart-crop", action="store_true", help="Center crop 16:9 to 9:16.")
    clip_p.add_argument("--loop", action="store_true", help="Enable 0.5s loop crossfade.")
    clip_p.add_argument("--subs", dest="subs", action="store_const", const=True, default=None, help="Enable audio-transcribed subtitles (default off).")
    clip_p.add_argument("--nosubs", dest="subs", action="store_const", const=False, help="Disable subtitles even if enabled in config.")
    clip_p.add_argument("--force-subs", action="store_true", help="Force subtitles even when confidence is low (subs!).")
    clip_p.add_argument("--lyrics", default="", help="Optional UTF-8 lyrics file (line 1 Telugu, line 2 optional English).")
    clip_p.add_argument("--sub-style", choices=["gold", "pop", "neon", "minimal"], default="gold", help="Subtitle visual style (default: gold).")
    clip_p.add_argument("--sub-pos", choices=["below", "over"], default="below", help="Subtitle placement (default: below).")
    clip_p.add_argument("--sub-offset", type=float, default=None, help="Subtitle sync offset in seconds (-3.0 to +3.0).")
    clip_p.add_argument("--beat", action="store_true", help="Add subtle +2%% scale pulse on detected audio beats.")
    clip_p.add_argument("--no-title", action="store_true", help="Hide the top song title overlay.")
    clip_p.add_argument("--output-dir", default="", help=f"Output parent folder (default: {READY_TO_POST_ROOT.name}/).")
    clip_p.set_defaults(func=_handle_clip)

    # Subcommand: silent
    sil_p = sub.add_parser("silent", help="Build a Silent Reel from an image/video + quote.")
    sil_p.add_argument("--media", required=True, help="Path to source image (.jpg/.png/.webp) or short video.")
    sil_p.add_argument("--quote", default="", help="Quote text (3-5 lines max).")
    sil_p.add_argument("--quote-file", default="", help="Optional UTF-8 file containing quote text.")
    sil_p.add_argument("--author", default="", help="Optional author/credit line.")
    sil_p.add_argument("--hook", default="", help="Optional opening hook text (max 6 words).")
    sil_p.add_argument("--song", default="", help="Reference song name for Instagram search.")
    sil_p.add_argument("--song-notes", default="", help="Reference notes for caption.txt.")
    sil_p.add_argument("--music-start", default="0:00", help="Suggested Instagram music start (MM:SS or seconds).")
    sil_p.add_argument("--duration", type=int, choices=[15, 20, 30], default=15)
    sil_p.add_argument("--style", choices=["Serif Elegant", "Clean Sans"], default="Serif Elegant")
    sil_p.add_argument("--position", choices=["upper", "center", "lower"], default="center")
    sil_p.add_argument("--no-pan", action="store_true", help="Disable gentle zoompan horizontal drift.")
    sil_p.add_argument("--no-loop", action="store_true", help="Disable 0.5s loop crossfade.")
    sil_p.add_argument("--variants", type=int, default=1, help="Number of look variants to generate.")
    sil_p.add_argument("--lyrics", default="", help="Optional Telugu+English lyrics file.")
    sil_p.add_argument("--sub-style", choices=["gold", "pop", "neon", "minimal", "Floating", "Karaoke", "Minimal"], default="gold")
    sil_p.add_argument("--sub-offset", type=float, default=0.0)
    sil_p.add_argument("--look", default="", help="Named look from filter_preset.json.")
    sil_p.add_argument("--backdrop", choices=["blur", "solid"], default="")
    sil_p.add_argument("--save-reference", action="store_true")
    sil_p.add_argument("--name", default="", help="Optional filename prefix.")
    sil_p.add_argument("--output-dir", default=str(SILENT_OUTPUT_DIR))
    sil_p.add_argument("--dry-run", action="store_true", help="Print final FFmpeg command and filter graph.")
    sil_p.set_defaults(func=_handle_silent)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    if not args.dry_run:
        encoder = "h264_nvenc" if detect_nvenc() else "libx264"
        logging.info("meherr-reel-studio initialized (encoder=%s)", encoder)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
