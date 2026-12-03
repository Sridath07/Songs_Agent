"""Meherr Reel Studio — Dark-themed Streamlit UI."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw
import yt_dlp
from yt_dlp.utils import download_range_func

from bot.config import ConfigError, load_server_config
from bot.formatting import format_timeframe_message
from bot.telegram_bot import deliver_reel_messages, is_pid_running, read_lock_pid
from config.constants import (
    BOT_LOCK_PATH,
    DEFAULT_TRADEMARK_PRESET,
    GRAIN_MAX,
    GRAIN_MIN,
    LOGS_DIR,
    OUTPUT_ROOT,
    READY_TO_POST_ROOT,
    SERVER_CONFIG_PATH,
    SILENT_DURATIONS,
    SUBTITLE_STYLES,
    SUBTITLE_SYNC_MAX_S,
    SUBTITLE_SYNC_MIN_S,
    SUBTITLE_SYNC_STEP_S,
)
from core.captions import format_clip_clock, load_history
from core.ffmpeg_utils import (
    apply_look_variant,
    detect_nvenc,
    format_timestamp,
    job_temp_dir,
    load_filter_preset,
    parse_timestamp,
    render_single_frame_preview,
    reset_filter_preset,
    run_ffmpeg,
    save_filter_preset,
)
from core.pipeline import JobResult, run_one_tap
from core.silent_builder import SilentReelConfig, build_silent_reel
from core.subtitles import (
    LyricBlock,
    align_blocks_to_whisper_words,
    check_telugu_ass_shaping,
    generate_ass_file,
    import_youtube_captions,
    parse_lyric_blocks,
    render_style_preview_clip,
    render_subtitle_sync_preview,
    shift_lyric_timings,
    transcribe_words_faster_whisper,
)
from core.youtube_clipper import (
    WindowCandidate,
    YouTubeAccessError,
    download_audio_for_analysis,
    extract_youtube_info,
    find_candidate_windows,
)

st.set_page_config(
    page_title="Meherr Reel Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark polish styling complementing .streamlit/config.toml
st.markdown(
    """
    <style>
    .stApp { background-color: #0A0A0D; color: #F2EFE9; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .meherr-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        background: #1A1A24;
        border: 1px solid #2E2E3E;
        color: #D4A373;
        font-size: 0.80rem;
        margin-right: 0.4rem;
    }
    .shot-card {
        background: #13131A;
        border: 1px solid #252533;
        border-radius: 10px;
        padding: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_nvenc_check() -> bool:
    return detect_nvenc()


@st.cache_resource
def cached_telugu_shaping_check() -> tuple[bool, str]:
    return check_telugu_ass_shaping()


@st.cache_data(show_spinner=False, ttl=600)
def cached_extract_info(url: str) -> dict[str, Any]:
    meta = extract_youtube_info(url)
    return {
        "title": meta.title,
        "channel": meta.channel,
        "duration_s": meta.duration_s,
        "max_height": meta.max_height,
        "has_heatmap": bool(meta.heatmap),
    }


def _init_session_state() -> None:
    if "preset" not in st.session_state:
        st.session_state["preset"] = load_filter_preset()
    if "job_running" not in st.session_state:
        st.session_state["job_running"] = False
    if "sidebar_preview_bytes" not in st.session_state:
        st.session_state["sidebar_preview_bytes"] = None
    if "yt_analysis" not in st.session_state:
        st.session_state["yt_analysis"] = None
    if "yt_candidates" not in st.session_state:
        st.session_state["yt_candidates"] = []
    if "yt_selected_option" not in st.session_state:
        st.session_state["yt_selected_option"] = 1
    if "yt_cand_previews" not in st.session_state:
        st.session_state["yt_cand_previews"] = {}
    if "yt_result" not in st.session_state:
        st.session_state["yt_result"] = None
    if "confirm_delete_folder" not in st.session_state:
        st.session_state["confirm_delete_folder"] = ""
    if "silent_result" not in st.session_state:
        st.session_state["silent_result"] = None
    if "sub_rows_yt" not in st.session_state:
        st.session_state["sub_rows_yt"] = []
    if "sub_rows_silent" not in st.session_state:
        st.session_state["sub_rows_silent"] = []
    if "tap_start_ts" not in st.session_state:
        st.session_state["tap_start_ts"] = time.time()


def _ensure_ui_cache_dir() -> Path:
    d = OUTPUT_ROOT / ".ui_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_sample_preview_image() -> Path:
    cache_dir = _ensure_ui_cache_dir()
    sample = cache_dir / "sample_16x9.jpg"
    if not sample.is_file():
        img = Image.new("RGB", (1280, 720), (18, 22, 34))
        draw = ImageDraw.Draw(img)
        for y in range(720):
            tone = int(16 + (y / 720) * 42)
            draw.line([(0, y), (1280, y)], fill=(tone, int(tone * 0.9), int(tone * 1.25)))
        draw.ellipse((460, 180, 820, 540), fill=(190, 128, 86))
        draw.rectangle((480, 440, 800, 580), fill=(26, 26, 36))
        img.save(sample, format="JPEG", quality=92)
    return sample


def _render_sidebar() -> dict[str, Any]:
    preset: dict[str, Any] = st.session_state["preset"]
    busy = st.session_state["job_running"]

    with st.sidebar:
        st.markdown("## Meherr Dark Trademark Filter")
        nvenc_ok = cached_nvenc_check()
        shaping_ok, shaping_msg = cached_telugu_shaping_check()
        enc_badge = "NVENC GPU" if nvenc_ok else "libx264 CPU"
        st.markdown(
            f'<span class="meherr-badge">1080x1920 · 30fps · Muted</span>'
            f'<span class="meherr-badge">{enc_badge}</span>',
            unsafe_allow_html=True,
        )
        if not shaping_ok:
            st.warning(f"Telugu ASS shaping check failed: {shaping_msg}")

        look_names = list((preset.get("looks") or DEFAULT_TRADEMARK_PRESET["looks"]).keys())
        cur_look = preset.get("active_look", look_names[0])
        if cur_look not in look_names:
            cur_look = look_names[0]

        chosen_look = st.selectbox(
            "Look Variant",
            options=look_names,
            index=look_names.index(cur_look),
            disabled=busy,
        )
        if chosen_look != preset.get("active_look"):
            preset = apply_look_variant(preset, chosen_look)
            st.session_state["preset"] = preset

        preset["backdrop"] = st.radio(
            "16:9 Backdrop",
            options=["blur", "solid"],
            index=0 if preset.get("backdrop", "blur") == "blur" else 1,
            format_func=lambda x: "Blurred (Default)" if x == "blur" else "Solid (#08080a)",
            horizontal=True,
            disabled=busy,
        )
        col_r, col_s = st.columns(2)
        with col_r:
            preset["rounded_corners"] = st.checkbox(
                "Rounded 28px",
                value=bool(preset.get("rounded_corners", True)),
                disabled=busy,
            )
        with col_s:
            preset["smart_crop"] = st.checkbox(
                "Smart 9:16 crop",
                value=bool(preset.get("smart_crop", False)),
                disabled=busy,
            )

        preset["brightness"] = st.slider(
            "Brightness", -0.30, 0.20, float(preset.get("brightness", -0.06)), 0.01, disabled=busy
        )
        preset["contrast"] = st.slider(
            "Contrast", 0.80, 1.50, float(preset.get("contrast", 1.08)), 0.01, disabled=busy
        )
        preset["saturation"] = st.slider(
            "Saturation", 0.00, 1.40, float(preset.get("saturation", 0.90)), 0.02, disabled=busy
        )
        preset["grain"] = st.slider(
            "Film Grain", GRAIN_MIN, GRAIN_MAX, int(preset.get("grain", 16)), 1, disabled=busy
        )
        preset["vignette_enabled"] = st.checkbox(
            "Vignette (PI/5)", value=bool(preset.get("vignette_enabled", True)), disabled=busy
        )

        preset["lut_path"] = st.text_input(
            "Optional .cube LUT path",
            value=str(preset.get("lut_path", "")),
            placeholder="C:\\path\\to\\grade.cube",
            disabled=busy,
        )

        st.divider()
        preset["hook_enabled"] = st.checkbox(
            "Hook Text (0.0–1.8s, max 6 words)",
            value=bool(preset.get("hook_enabled", True)),
            disabled=busy,
        )
        preset["hook_text"] = st.text_input(
            "Default Hook Text",
            value=str(preset.get("hook_text", "")),
            max_chars=60,
            disabled=busy,
        )
        preset["watermark_enabled"] = st.checkbox(
            "Watermark (@meherr.verse)",
            value=bool(preset.get("watermark_enabled", True)),
            disabled=busy,
        )
        preset["loop_crossfade"] = st.checkbox(
            "Loop Crossfade (0.5s)",
            value=bool(preset.get("loop_crossfade", False)),
            disabled=busy,
        )

        if st.button("Preview look (<2s)", use_container_width=True, disabled=busy):
            sample = _get_sample_preview_image()
            out_prev = _ensure_ui_cache_dir() / "sidebar_preview.jpg"
            render_single_frame_preview(
                sample,
                out_prev,
                preset,
                mode="youtube",
                hook_text=preset.get("hook_text", ""),
            )
            st.session_state["sidebar_preview_bytes"] = out_prev.read_bytes()

        if st.session_state.get("sidebar_preview_bytes"):
            st.image(
                st.session_state["sidebar_preview_bytes"],
                caption=f"Look Preview · {preset.get('active_look')}",
                use_container_width=True,
            )

        c_save, c_rst = st.columns(2)
        with c_save:
            if st.button("Save as Default Trademark Preset", use_container_width=True, disabled=busy):
                save_filter_preset(preset)
                st.success("Saved preset!")
        with c_rst:
            if st.button("Reset Default", use_container_width=True, disabled=busy):
                st.session_state["preset"] = reset_filter_preset()
                st.rerun()

        st.divider()
        st.markdown("### Recent Outputs (Last 10)")
        history = load_history()
        if not history:
            st.caption("No exports yet.")
        else:
            for item in history:
                label = f"[{item.get('kind', 'reel')}] {item.get('title', '')[:28]}"
                with st.expander(label, expanded=False):
                    st.caption(f"{item.get('created_at', '')} · {item.get('look', '')}")
                    cov = Path(str(item.get("cover_path", "")))
                    if cov.is_file():
                        st.image(str(cov), use_container_width=True)
                    vid = Path(str(item.get("video_path", "")))
                    if vid.is_file():
                        st.caption(str(vid.name))

    return preset


def _subtitle_editor_panel(
    key_prefix: str,
    duration_s: float,
    yt_url: str = "",
    busy: bool = False,
    default_enabled: bool = False,
) -> tuple[bool, list[LyricBlock], str, float]:
    """Render Phase 3 flowing Telugu + English subtitle controls."""
    enabled = st.checkbox(
        "Enable Flowing Subtitles (auto YouTube captions or pasted Telugu+English lyrics)",
        value=default_enabled,
        key=f"{key_prefix}_sub_on",
        disabled=busy,
    )
    if not enabled:
        return False, [], "Floating", 0.0

    st.info(
        "Automatic speech recognition of sung Telugu can be inaccurate — "
        "pasting Telugu + English lyrics below is strongly recommended."
    )
    raw_lyrics = st.text_area(
        "Paste Lyrics (blank-line separated blocks: line 1 Telugu, line 2 optional English)",
        height=150,
        key=f"{key_prefix}_lyrics_txt",
        placeholder="నువ్వంటే నాకు ప్రాణం\nYou are my very breath\n\nమౌనం కూడా పాటైంది\nEven silence became a song",
        disabled=busy,
    )

    col_parse, col_yt, col_wh = st.columns(3)
    with col_parse:
        if st.button("Parse Blocks", key=f"{key_prefix}_parse_btn", disabled=busy, use_container_width=True):
            blocks = parse_lyric_blocks(raw_lyrics, default_duration_s=duration_s)
            st.session_state[f"sub_rows_{key_prefix}"] = [
                {"telugu": b.telugu, "english": b.english, "start_s": b.start_s, "end_s": b.end_s}
                for b in blocks
            ]

    with col_yt:
        if yt_url and st.button(
            "Import YT Captions", key=f"{key_prefix}_yt_cap_btn", disabled=busy, use_container_width=True
        ):
            try:
                imported = import_youtube_captions(yt_url)
                if not imported:
                    st.warning("No YouTube captions found for Telugu/English.")
                else:
                    st.session_state[f"sub_rows_{key_prefix}"] = [
                        {"telugu": b.telugu, "english": b.english, "start_s": b.start_s, "end_s": b.end_s}
                        for b in imported
                    ]
            except Exception as exc:
                st.warning(f"Could not import captions: {exc}")

    with col_wh:
        whisper_model = st.selectbox(
            "Whisper size", ["small", "medium"], key=f"{key_prefix}_wh_sz", disabled=busy
        )
        if yt_url and st.button(
            "Auto-align (faster-whisper)", key=f"{key_prefix}_wh_btn", disabled=busy, use_container_width=True
        ):
            blocks = parse_lyric_blocks(raw_lyrics, default_duration_s=duration_s)
            if not blocks:
                st.warning("Paste lyrics first before running Whisper alignment.")
            else:
                try:
                    cache_dir = _ensure_ui_cache_dir() / "wh_aud"
                    aud = download_audio_for_analysis(yt_url, cache_dir)
                    words = transcribe_words_faster_whisper(aud, model_size=whisper_model)
                    aligned = align_blocks_to_whisper_words(blocks, words, total_duration_s=duration_s)
                    st.session_state[f"sub_rows_{key_prefix}"] = [
                        {"telugu": b.telugu, "english": b.english, "start_s": b.start_s, "end_s": b.end_s}
                        for b in aligned
                    ]
                    st.success("Aligned timings using faster-whisper!")
                except ImportError as exc:
                    st.warning(str(exc))
                except Exception as exc:
                    st.error(f"Whisper alignment failed: {exc}")

    rows: list[dict[str, Any]] = st.session_state.get(f"sub_rows_{key_prefix}", [])
    if not rows and raw_lyrics.strip():
        blocks = parse_lyric_blocks(raw_lyrics, default_duration_s=duration_s)
        rows = [{"telugu": b.telugu, "english": b.english, "start_s": b.start_s, "end_s": b.end_s} for b in blocks]
        st.session_state[f"sub_rows_{key_prefix}"] = rows

    # Tap-to-mark helper
    if rows:
        with st.expander("Tap-to-Mark Timing Helper", expanded=False):
            c_reset, c_mark, c_idx = st.columns([1, 1, 1])
            with c_idx:
                target_idx = st.number_input(
                    "Line #", min_value=0, max_value=max(0, len(rows) - 1), value=0, step=1, key=f"{key_prefix}_tap_idx"
                )
            with c_reset:
                if st.button("Reset Timer (0.0s)", key=f"{key_prefix}_tap_rst", disabled=busy):
                    st.session_state["tap_start_ts"] = time.time()
            with c_mark:
                if st.button("Mark Start Now", key=f"{key_prefix}_tap_mark", disabled=busy):
                    elapsed = round(time.time() - st.session_state["tap_start_ts"], 2)
                    idx_i = int(target_idx)
                    rows[idx_i]["start_s"] = elapsed
                    rows[idx_i]["end_s"] = max(elapsed + 2.0, float(rows[idx_i]["end_s"]))
                    st.session_state[f"sub_rows_{key_prefix}"] = rows

        edited = st.data_editor(
            rows,
            num_rows="dynamic",
            use_container_width=True,
            key=f"{key_prefix}_sub_table",
        )
        st.session_state[f"sub_rows_{key_prefix}"] = edited
        rows = edited

    col_st, col_off = st.columns(2)
    with col_st:
        sub_style = st.selectbox(
            "Subtitle Style", ["Floating", "Karaoke", "Minimal"], key=f"{key_prefix}_sub_style", disabled=busy
        )
    with col_off:
        sync_offset = st.slider(
            "Sync Offset (seconds)",
            SUBTITLE_SYNC_MIN_S,
            SUBTITLE_SYNC_MAX_S,
            0.0,
            SUBTITLE_SYNC_STEP_S,
            key=f"{key_prefix}_sub_off",
            disabled=busy,
        )

    final_blocks: list[LyricBlock] = []
    for i, r in enumerate(rows):
        te = str(r.get("telugu", "")).strip()
        if not te:
            continue
        s_t = float(r.get("start_s", 0.0))
        e_t = float(r.get("end_s", s_t + 2.5))
        final_blocks.append(LyricBlock(i, te, str(r.get("english", "")).strip(), s_t, e_t))

    if abs(sync_offset) > 1e-6:
        final_blocks = shift_lyric_timings(final_blocks, sync_offset)

    return True, final_blocks, sub_style, sync_offset


def _render_output_downloads(
    key_prefix: str,
    video_path: Path,
    cover_path: Path,
    caption_path: Path,
    reference_path: Path | None = None,
) -> None:
    col_v, col_c = st.columns([2, 1])
    with col_v:
        if video_path.is_file():
            st.video(str(video_path))
    with col_c:
        if cover_path.is_file():
            st.image(str(cover_path), caption="Generated Cover JPG", use_container_width=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        if video_path.is_file():
            st.download_button(
                "Download Muted Reel (.mp4)",
                data=video_path.read_bytes(),
                file_name=video_path.name,
                mime="video/mp4",
                key=f"{key_prefix}_dl_mp4",
                use_container_width=True,
            )
    with d2:
        if cover_path.is_file():
            st.download_button(
                "Download Cover (.jpg)",
                data=cover_path.read_bytes(),
                file_name=cover_path.name,
                mime="image/jpeg",
                key=f"{key_prefix}_dl_jpg",
                use_container_width=True,
            )
    with d3:
        if caption_path.is_file():
            st.download_button(
                "Download Captions (.txt)",
                data=caption_path.read_bytes(),
                file_name=caption_path.name,
                mime="text/plain",
                key=f"{key_prefix}_dl_txt",
                use_container_width=True,
            )

    if reference_path and reference_path.is_file():
        st.caption(f"Local-only sync reference saved (DO NOT UPLOAD): `{reference_path}`")

    if caption_path.is_file():
        with st.expander("View Captions, Hashtags & Audio Hint", expanded=True):
            st.text(caption_path.read_text(encoding="utf-8"))


def _render_lowres_window_preview(url: str, start_s: float, end_s: float, idx: int) -> Path:
    """Download a tiny low-res range preview into .tmp/ and transcode to fast 360x640 MP4."""
    cache_dir = _ensure_ui_cache_dir()
    out_mp4 = cache_dir / f"cand_preview_{idx}.mp4"
    preview_dur = min(8.0, max(2.0, end_s - start_s))
    with job_temp_dir("ui_prev") as job_dir:
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "cachedir": False,
            "format": "bestvideo[height<=480][ext=mp4]/best[height<=480]/worst",
            "outtmpl": str(job_dir / "src.%(ext)s"),
            "download_ranges": download_range_func(None, [(max(0.0, start_s), max(0.0, start_s) + preview_dur)]),
            "force_keyframes_at_cuts": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        matches = sorted(job_dir.glob("src.*"))
        if not matches:
            raise RuntimeError("Could not download low-res preview snippet.")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            matches[0].name,
            "-vf",
            "scale=640:-2:flags=fast_bilinear",
            "-t",
            f"{preview_dur:.2f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-movflags",
            "+faststart",
            "prev.mp4",
        ]
        run_ffmpeg(cmd, cwd=job_dir)
        shutil.copy2(job_dir / "prev.mp4", out_mp4)
    return out_mp4


def _tab_youtube_reel(preset: dict[str, Any]) -> None:
    busy = st.session_state["job_running"]
    st.warning(
        "Audio is removed to avoid audio claims. Visuals from official music videos may still be "
        "restricted. Prefer your own or stock footage when possible."
    )

    col_url, col_dur, col_start = st.columns([3, 1, 1])
    with col_url:
        yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", disabled=busy)
    with col_dur:
        duration_s = st.number_input("Duration (s)", min_value=10, max_value=60, value=30, step=5, disabled=busy)
    with col_start:
        manual_start_raw = st.text_input("Manual Start (optional)", placeholder="01:14 or 74", disabled=busy)

    vid_duration_s = 0.0
    if yt_url.strip():
        try:
            info = cached_extract_info(yt_url.strip())
            vid_duration_s = float(info["duration_s"] or 0.0)
            hm_txt = "Yes" if info["has_heatmap"] else "No (will use Audio Energy Peak)"
            st.caption(
                f"**{info['title']}** · {info['channel']} · {format_timestamp(info['duration_s'])} · "
                f"Max height: {info['max_height']}p · Heatmap: {hm_txt}"
            )
        except YouTubeAccessError as exc:
            st.error(str(exc))

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        song_name = st.text_input("Song Name override (optional)", placeholder="Auto-cleaned from title", disabled=busy)
    with c2:
        hook_override = st.text_input("Hook Text override (max 6 words)", value=str(preset.get("hook_text", "")), disabled=busy)
    with c3:
        st.write("")
        subs_on = st.checkbox(
            "Subtitles",
            value=False,
            help="Burn audio-transcribed or aligned lyric subtitles",
            disabled=busy,
        )

    sub_style = "gold"
    sub_pos = "below"
    sub_offset = 0.0
    force_subs = False
    beat_pulse = False
    notitle = False
    yt_lyrics_text = ""

    if subs_on:
        with st.expander("Subtitle Settings & Lyrics (Telugu / English)", expanded=True):
            st.caption(
                "Honest accuracy note: for sung Telugu, pasting Telugu (line 1) + optional English (line 2) "
                "gives the sharpest result. Auto audio transcription falls back gracefully when confidence is low."
            )
            sc1, sc2, sc3, sc4 = st.columns([2, 1, 2, 1])
            with sc1:
                sub_style = st.selectbox("Style", list(SUBTITLE_STYLES), index=0, key="yt_sub_style", disabled=busy)
            with sc2:
                sub_pos = st.selectbox("Placement", ["below", "over"], index=0, key="yt_sub_pos", disabled=busy)
            with sc3:
                sub_offset = st.slider(
                    "Offset (s)",
                    SUBTITLE_SYNC_MIN_S,
                    SUBTITLE_SYNC_MAX_S,
                    0.0,
                    SUBTITLE_SYNC_STEP_S,
                    key="yt_sub_offset",
                    disabled=busy,
                )
            with sc4:
                st.write("")
                preview_styles_clicked = st.button("Preview style", key="yt_prev_styles", disabled=busy, use_container_width=True)

            o1, o2, o3 = st.columns(3)
            with o1:
                force_subs = st.checkbox("Force even if low confidence (subs!)", value=False, key="yt_force_subs", disabled=busy)
            with o2:
                beat_pulse = st.checkbox("Subtle beat pulse (+2%)", value=False, key="yt_sub_beat", disabled=busy)
            with o3:
                notitle = st.checkbox("Hide top song title", value=False, key="yt_sub_notitle", disabled=busy)

            yt_lyrics_text = st.text_area(
                "Lyrics (optional — blank-line separated blocks: line 1 Telugu, line 2 optional English)",
                height=115,
                key="yt_sub_lyrics",
                placeholder="నువ్వంటే నాకు ప్రాణం\nYou are my very breath\n\nమౌనం కూడా పాటైంది\nEven silence became a song",
                disabled=busy,
            )

            if preview_styles_clicked:
                try:
                    cache_dir = _ensure_ui_cache_dir() / "style_previews"
                    preview_map: dict[str, str] = {}
                    with st.spinner("Rendering 3s preview clips for gold, pop, neon, minimal..."):
                        for st_name in SUBTITLE_STYLES:
                            out_p = cache_dir / f"preview_{st_name}_{sub_pos}.mp4"
                            render_style_preview_clip(
                                style=st_name,
                                subpos=sub_pos,
                                song_title=song_name.strip() or "Sample Song - Artist",
                                dest_mp4=out_p,
                            )
                            preview_map[st_name] = str(out_p)
                    st.session_state["yt_style_previews"] = preview_map
                except Exception as exc:
                    st.error(f"Style preview failed: {exc}")

            prev_map = st.session_state.get("yt_style_previews") or {}
            if prev_map:
                p_cols = st.columns(len(SUBTITLE_STYLES))
                for col, st_name in zip(p_cols, SUBTITLE_STYLES):
                    with col:
                        st.caption(f"**{st_name}**")
                        pv = prev_map.get(st_name)
                        if pv and Path(pv).is_file():
                            st.video(pv)

    manual_start_s: float | None = None
    if manual_start_raw.strip():
        try:
            manual_start_s = parse_timestamp(manual_start_raw.strip())
        except ValueError as exc:
            st.error(f"Invalid start time: {exc}")
            return

    b_detect, b_render = st.columns([1, 2])
    with b_detect:
        detect_clicked = st.button("Auto-detect Top 5 Windows", disabled=busy, use_container_width=True)
    with b_render:
        render_clicked = st.button("Render Continuous Reel", type="primary", disabled=busy, use_container_width=True)

    if detect_clicked:
        if not yt_url.strip():
            st.error("Enter a YouTube URL first.")
        else:
            st.session_state["job_running"] = True
            try:
                with st.spinner("Analyzing heatmap & audio energy to rank top 5 windows..."):
                    meta = extract_youtube_info(yt_url.strip())
                    with job_temp_dir("ui_detect") as jdir:
                        cands = find_candidate_windows(
                            metadata=meta,
                            duration_s=float(duration_s),
                            job_dir=jdir,
                            manual_start_s=manual_start_s,
                            top_k=5,
                        )
                    st.session_state["yt_candidates"] = [c.to_dict() for c in cands]
                    st.session_state["yt_selected_option"] = 1
                    st.session_state["yt_cand_previews"] = {}
            except Exception as exc:
                st.error(str(exc))
            finally:
                st.session_state["job_running"] = False

    cands_raw: list[dict[str, Any]] = st.session_state.get("yt_candidates") or []
    if cands_raw:
        st.markdown("### Top Candidate Windows")
        selected_opt = int(st.session_state.get("yt_selected_option", 1))
        for idx, c_dict in enumerate(cands_raw, start=1):
            c_start = float(c_dict["start_s"])
            c_end = float(c_dict["end_s"])
            c_score = float(c_dict.get("score", 0.0))
            c_src = str(c_dict.get("source", ""))
            force_h = vid_duration_s > 3600.0 or c_end >= 3600.0
            range_str = f"{format_clip_clock(c_start, force_h)} – {format_clip_clock(c_end, force_h)}"
            marker = " ✅ Selected" if idx == selected_opt else ""

            col_info, col_prev, col_use = st.columns([3, 1, 1])
            with col_info:
                st.markdown(f"**Option {idx}**{marker} · `{range_str}` · score `{c_score:.3f}` · _{c_src}_")
            with col_prev:
                if st.button("Preview", key=f"cand_prev_{idx}", disabled=busy or not yt_url.strip(), use_container_width=True):
                    try:
                        with st.spinner(f"Building low-res preview for Option {idx}..."):
                            prev_path = _render_lowres_window_preview(yt_url.strip(), c_start, c_end, idx)
                            st.session_state["yt_cand_previews"][str(idx)] = str(prev_path)
                    except Exception as exc:
                        st.error(f"Preview failed: {exc}")
            with col_use:
                if st.button("Use this one", key=f"cand_use_{idx}", disabled=busy, use_container_width=True):
                    st.session_state["yt_selected_option"] = idx
                    st.rerun()

            prev_str = st.session_state.get("yt_cand_previews", {}).get(str(idx))
            if prev_str and Path(prev_str).is_file():
                st.video(prev_str)

    if render_clicked:
        if not yt_url.strip():
            st.error("Enter a YouTube URL first.")
        else:
            st.session_state["job_running"] = True
            prog = st.progress(0.0, text="Starting one-tap pipeline...")
            try:
                overrides: dict[str, Any] = {
                    "duration": int(duration_s),
                    "option": int(st.session_state.get("yt_selected_option", 1)),
                    "preset": preset,
                    "subs": bool(subs_on),
                    "sub_style": sub_style,
                    "sub_pos": sub_pos,
                    "sub_offset": float(sub_offset),
                    "force_subs": bool(force_subs),
                    "beat": bool(beat_pulse),
                    "notitle": bool(notitle),
                }
                if yt_lyrics_text.strip():
                    overrides["lyrics_text"] = yt_lyrics_text
                if manual_start_s is not None:
                    overrides["start"] = manual_start_s
                if song_name.strip():
                    overrides["song_name"] = song_name.strip()
                if hook_override.strip():
                    overrides["hook_text"] = hook_override.strip()
                elif not preset.get("hook_enabled", True):
                    overrides["nohook"] = True
                if cands_raw and manual_start_s is None:
                    overrides["candidates"] = [WindowCandidate.from_dict(c) for c in cands_raw]

                res = run_one_tap(
                    yt_url.strip(),
                    overrides=overrides,
                    progress_cb=lambda stage, frac, _m: prog.progress(frac, text=stage),
                )
                st.session_state["yt_result"] = res
                st.session_state["yt_last_overrides"] = {
                    k: v for k, v in overrides.items() if k != "candidates"
                }
                st.session_state["yt_last_url"] = yt_url.strip()
            except Exception as exc:
                st.error(str(exc))
            finally:
                st.session_state["job_running"] = False

    yt_res = st.session_state.get("yt_result")
    if isinstance(yt_res, JobResult):
        for w in yt_res.warnings:
            st.warning(w)
        st.success(
            f"Saved to `{yt_res.folder_path}` · Song: **{yt_res.song}** · "
            f"Window: `{format_clip_clock(yt_res.chosen_window.start_s)} – {format_clip_clock(yt_res.chosen_window.end_s)}` "
            f"({yt_res.chosen_window.source}) · Subtitles: `{yt_res.subtitles_status}`"
        )
        if yt_res.subtitles_requested:
            st.caption(
                f"Subtitle confidence: **{yt_res.subtitle_confidence}%** · "
                f"Mode: `{yt_res.subtitle_mode}` · Style: `{yt_res.subtitle_style}` · "
                f"Source: `{yt_res.caption_source}`"
            )
        if yt_res.subtitle_phrases:
            with st.expander("Edit Subtitle Phrases & Re-render", expanded=False):
                table_rows = [
                    {
                        "index": int(p.get("index", idx)),
                        "start_s": float(p.get("start_s", 0.0)),
                        "end_s": float(p.get("end_s", 1.0)),
                        "telugu": str(p.get("telugu", "")),
                        "english": str(p.get("english", "")),
                    }
                    for idx, p in enumerate(yt_res.subtitle_phrases)
                ]
                edited_phrases = st.data_editor(
                    table_rows,
                    num_rows="dynamic",
                    use_container_width=True,
                    key="yt_phrase_editor",
                )
                if st.button("Re-render with Edited Phrases", key="yt_rerender_phrases", disabled=busy):
                    last_url = str(st.session_state.get("yt_last_url") or yt_res.url)
                    last_ov = copy.deepcopy(st.session_state.get("yt_last_overrides") or {})
                    last_ov["subs"] = True
                    last_ov["start"] = yt_res.chosen_window.start_s
                    last_ov["subtitle_phrases"] = edited_phrases
                    last_ov["sub_style"] = sub_style if subs_on else yt_res.subtitle_style
                    last_ov["sub_pos"] = sub_pos if subs_on else yt_res.subtitle_pos
                    last_ov["sub_offset"] = float(sub_offset) if subs_on else yt_res.subtitle_offset_s
                    try:
                        st.session_state["job_running"] = True
                        prog2 = st.progress(0.0, text="Re-rendering with edited phrases...")
                        new_res = run_one_tap(
                            last_url,
                            overrides=last_ov,
                            progress_cb=lambda stage, frac, _m: prog2.progress(frac, text=stage),
                        )
                        st.session_state["yt_result"] = new_res
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
                    finally:
                        st.session_state["job_running"] = False

        _render_output_downloads(
            "yt",
            yt_res.reel_path,
            yt_res.cover_path,
            yt_res.caption_path,
        )


def _get_ready_to_post_root() -> Path:
    if SERVER_CONFIG_PATH.is_file():
        try:
            return load_server_config(SERVER_CONFIG_PATH).resolved_ready_to_post_dir()
        except ConfigError:
            pass
    return READY_TO_POST_ROOT


def _resend_folder_to_telegram(folder: Path, info: dict[str, Any], caption_text: str) -> int:
    """Send a packaged Ready-to-Post folder to all allowed Telegram users."""
    from telegram import Bot  # noqa: PLC0415
    from telegram.request import HTTPXRequest  # noqa: PLC0415

    cfg = load_server_config(SERVER_CONFIG_PATH)
    tg_reel = folder / "reel_telegram.mp4"
    cover = folder / "cover.jpg"

    win = info.get("chosen_window") or {}
    durations = info.get("durations") or {}
    cands = info.get("candidates") or []
    subs_meta = info.get("subtitles") or {}
    subtitles_status = str(subs_meta.get("status") or ("on" if subs_meta.get("enabled") else "off"))
    song = str(info.get("song") or info.get("title") or folder.name)

    # Extract short/poetic caption and hashtags from caption.txt if present
    short_cap = song
    hashtags_line = ""
    if caption_text:
        blocks = caption_text.split("=== ")
        for blk in blocks:
            if blk.startswith("CAPTION VARIANT 2 (POETIC) ==="):
                body = blk.split("\n", 1)[1].strip() if "\n" in blk else ""
                if body:
                    short_cap = body
            elif blk.startswith("HASHTAGS"):
                body = blk.split("\n", 1)[1].strip() if "\n" in blk else ""
                if body:
                    hashtags_line = body

    async def _send_all() -> int:
        req = HTTPXRequest(
            connect_timeout=30.0,
            read_timeout=120.0,
            write_timeout=300.0,
            media_write_timeout=300.0,
            pool_timeout=30.0,
        )
        bot = Bot(token=cfg.telegram_token, request=req)
        sent = 0
        async with bot:
            for uid in cfg.allowed_user_ids:
                await deliver_reel_messages(
                    bot=bot,
                    chat_id=uid,
                    job_id=str(info.get("job_id") or folder.name[:12]),
                    telegram_reel_path=tg_reel if tg_reel.is_file() else None,
                    cover_path=cover if cover.is_file() else None,
                    short_caption=short_cap,
                    hashtags_line=hashtags_line,
                    song=song,
                    start_s=float(win.get("start_s", 0.0)),
                    end_s=float(win.get("end_s", durations.get("clip_s", 30.0))),
                    source=str(win.get("source", "Audio Energy Peak")),
                    video_duration_s=float(durations.get("source_s", 0.0)),
                    clip_duration_s=float(durations.get("clip_s", 30.0)),
                    subtitles_status=subtitles_status,
                    option_index=int(info.get("option_index", 1)),
                    total_options=max(1, len(cands)),
                    show_option_line=int(info.get("option_index", 1)) > 1,
                )
                sent += 1
        return sent

    return asyncio.run(_send_all())


def _tab_ready_to_post() -> None:
    st.subheader("Telegram Bot Status & Ready-to-Post Queue")

    # Bot status from lock file + last 20 log lines
    lock_pid = read_lock_pid(BOT_LOCK_PATH)
    bot_running = bool(lock_pid and is_pid_running(lock_pid))
    col_st, col_rf = st.columns([4, 1])
    with col_st:
        if bot_running:
            st.success(f"Telegram Bot: **Running** (PID `{lock_pid}`)")
        else:
            st.warning("Telegram Bot: **Stopped** (launch with `.\\start_bot.ps1`)")
    with col_rf:
        if st.button("Refresh", key="rtp_refresh", use_container_width=True):
            st.rerun()

    log_path = LOGS_DIR / "bot.log"
    with st.expander("Bot Log (Last 20 lines)", expanded=False):
        if log_path.is_file():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            st.code("\n".join(lines[-20:]) or "(log is empty)")
        else:
            st.caption("No logs/bot.log found yet.")

    ready_root = _get_ready_to_post_root()
    if not ready_root.exists():
        st.info(f"No reels packaged in `{ready_root}` yet.")
        return

    folders = sorted(
        [p for p in ready_root.iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not folders:
        st.info(f"No reels packaged in `{ready_root}` yet.")
        return

    for folder in folders:
        info_file = folder / "info.json"
        reel_file = folder / "reel.mp4"
        tg_file = folder / "reel_telegram.mp4"
        cover_file = folder / "cover.jpg"
        cap_file = folder / "caption.txt"

        info: dict[str, Any] = {}
        if info_file.is_file():
            try:
                info = json.loads(info_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                info = {}

        title = str(info.get("title") or folder.name)
        created = str(info.get("created_at") or "")
        song = str(info.get("song") or title)
        win = info.get("chosen_window") or {}
        dur = info.get("durations") or {}
        reel_mb = (reel_file.stat().st_size / (1024 * 1024)) if reel_file.is_file() else 0.0
        tg_mb = (tg_file.stat().st_size / (1024 * 1024)) if tg_file.is_file() else 0.0
        cap_txt = cap_file.read_text(encoding="utf-8") if cap_file.is_file() else ""

        with st.container(border=True):
            c_thumb, c_body = st.columns([1, 2])
            with c_thumb:
                if cover_file.is_file():
                    st.image(str(cover_file), use_container_width=True)
                if reel_file.is_file():
                    st.video(str(reel_file))

            with c_body:
                st.markdown(f"#### {title}")
                st.caption(
                    f"Date: `{created or folder.name[:15]}` · "
                    f"reel.mp4: `{reel_mb:.1f} MB` · reel_telegram.mp4: `{tg_mb:.1f} MB`"
                )
                subs_meta = info.get("subtitles") or {}
                subs_status = str(subs_meta.get("status") or ("on" if subs_meta.get("enabled") else "off"))
                tf_block = format_timeframe_message(
                    song=song,
                    start_s=float(win.get("start_s", 0.0)),
                    end_s=float(win.get("end_s", dur.get("clip_s", 30.0))),
                    source=str(win.get("source", "Audio Energy Peak")),
                    video_duration_s=float(dur.get("source_s", 0.0)),
                    subtitles_status=subs_status,
                )
                copy_content = f"{cap_txt.strip()}\n\n{tf_block}" if cap_txt.strip() else tf_block
                st.code(copy_content, language=None)

                b_open, b_tg, b_del = st.columns(3)
                with b_open:
                    if st.button("Open folder", key=f"open_{folder.name}", use_container_width=True):
                        try:
                            os.startfile(str(folder))  # type: ignore[attr-defined]
                        except Exception as exc:
                            st.error(f"Could not open folder: {exc}")
                with b_tg:
                    if st.button("Re-send to Telegram", key=f"tg_{folder.name}", use_container_width=True):
                        try:
                            sent_n = _resend_folder_to_telegram(folder, info, cap_txt)
                            st.success(f"Sent to {sent_n} authorized Telegram chat(s).")
                        except Exception as exc:
                            st.error(f"Telegram send failed: {exc}")
                with b_del:
                    confirm_key = st.session_state.get("confirm_delete_folder", "")
                    if confirm_key == str(folder):
                        if st.button("Confirm Delete", key=f"del2_{folder.name}", type="primary", use_container_width=True):
                            shutil.rmtree(folder, ignore_errors=True)
                            st.session_state["confirm_delete_folder"] = ""
                            st.rerun()
                    else:
                        if st.button("Delete", key=f"del1_{folder.name}", use_container_width=True):
                            st.session_state["confirm_delete_folder"] = str(folder)
                            st.rerun()


def _tab_silent_builder(preset: dict[str, Any]) -> None:
    busy = st.session_state["job_running"]

    uploaded = st.file_uploader(
        "Upload Image (.jpg/.png/.webp) or Short Video (.mp4/.mov/.mkv)",
        type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "mkv", "webm"],
        disabled=busy,
    )

    col_q, col_meta = st.columns([2, 1])
    with col_q:
        quote = st.text_area(
            "Quote (3–5 lines max)",
            height=130,
            placeholder="Some nights only the silence understands what you never said.",
            disabled=busy,
        )
        author = st.text_input("Author / Credit Line (optional)", placeholder="Meherr", disabled=busy)
        hook_text = st.text_input(
            "Opening Hook (0.0–1.8s, max 6 words, optional)",
            value=str(preset.get("hook_text", "")),
            disabled=busy,
        )

    with col_meta:
        duration_s = st.selectbox("Duration (seconds)", list(SILENT_DURATIONS), index=0, disabled=busy)
        text_style = st.selectbox("Text Style", ["Serif Elegant", "Clean Sans"], index=0, disabled=busy)
        position = st.selectbox("Safe-Zone Position", ["upper", "center", "lower"], index=1, disabled=busy)
        pan_drift = st.checkbox("Gentle Pan Drift (Images)", value=True, disabled=busy)
        save_ref = st.checkbox("Save _REFERENCE_DO_NOT_UPLOAD.mp4 (if video has audio)", value=False, disabled=busy)

    s1, s2, s3 = st.columns(3)
    with s1:
        song_name = st.text_input("Target Song Name (reference only)", placeholder="Nuvvunte Chaley", disabled=busy)
    with s2:
        song_notes = st.text_input("Song Notes (reference only)", placeholder="Acoustic bridge", disabled=busy)
    with s3:
        music_start_raw = st.text_input("Suggested IG Music Start", value="0:00", disabled=busy)

    sub_on, sub_blocks, sub_style, _ = _subtitle_editor_panel("silent", float(duration_s), busy=busy)

    if st.button("Build Silent Reel", type="primary", disabled=busy, use_container_width=True):
        if uploaded is None:
            st.error("Upload an image or short video first.")
        elif not quote.strip():
            st.error("Enter a quote to render.")
        else:
            st.session_state["job_running"] = True
            prog = st.progress(0.0, text="Preparing Silent Reel...")
            try:
                cache_dir = _ensure_ui_cache_dir()
                src_path = cache_dir / f"upload_{Path(uploaded.name).name}"
                src_path.write_bytes(uploaded.getvalue())

                ass_file = None
                if sub_on and sub_blocks:
                    ass_file = cache_dir / "silent_subs.ass"
                    generate_ass_file(sub_blocks, ass_file, style=sub_style)  # type: ignore[arg-type]

                silent_preset = copy.deepcopy(preset)
                # Default loop crossfade ON for Silent Reels unless user turned it off explicitly
                if "loop_crossfade" not in silent_preset:
                    silent_preset["loop_crossfade"] = True

                suggested_start = parse_timestamp(music_start_raw.strip()) if music_start_raw.strip() else 0.0
                cfg = SilentReelConfig(
                    media_path=src_path,
                    quote=quote,
                    author=author,
                    hook_text=hook_text,
                    song_name=song_name,
                    song_notes=song_notes,
                    suggested_start_s=float(suggested_start or 0.0),
                    duration_s=int(duration_s),
                    text_style=text_style,  # type: ignore[arg-type]
                    position=position,  # type: ignore[arg-type]
                    pan_drift=pan_drift,
                    save_reference=save_ref,
                    ass_path=ass_file,
                )
                res = build_silent_reel(
                    cfg,
                    preset=silent_preset,
                    progress_cb=lambda f, m: prog.progress(f, text=m),
                )
                st.session_state["silent_result"] = res
            except Exception as exc:
                st.error(str(exc))
            finally:
                st.session_state["job_running"] = False

    s_res = st.session_state.get("silent_result")
    if s_res is not None:
        _render_output_downloads(
            "silent",
            s_res.video_path,
            s_res.cover_path,
            s_res.caption_path,
            s_res.reference_path,
        )


def main() -> None:
    _init_session_state()
    st.title("Meherr Reel Studio")
    st.caption("Muted 9:16 (1080×1920 @ 30fps) Instagram Reels with the Meherr Dark Trademark Filter")

    preset = _render_sidebar()
    tab_yt, tab_ready, tab_silent = st.tabs(["YouTube Reel", "Ready to Post", "Silent Reel Builder"])
    with tab_yt:
        _tab_youtube_reel(preset)
    with tab_ready:
        _tab_ready_to_post()
    with tab_silent:
        _tab_silent_builder(preset)


if __name__ == "__main__":
    main()
