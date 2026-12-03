"""Premium ASS visual subtitle generator, font staging, and startup shaping self-test."""

from __future__ import annotations

import functools
import logging
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from config.constants import (
    ASSETS_FONTS_DIR,
    ENGLISH_FONT_ORDER,
    REEL_HEIGHT,
    REEL_WIDTH,
    SAFE_X_MAX,
    SAFE_X_MIN,
    SAFE_Y_MAX,
    SAFE_Y_MIN,
    SUBTITLE_SELFTEST_PNG,
    SUBTITLE_STYLE_DEFAULT,
    TELUGU_FONT_ORDER,
    WINDOWS_FONTS_DIR,
    get_format_spec,
)
from core.ffmpeg_utils import job_temp_dir, resolve_font_path

logger = logging.getLogger("meherr_reel_studio.subtitle_style")

SubtitleStyleName = Literal["gold", "pop", "neon", "minimal", "Floating", "Karaoke", "Minimal"]

_INDIC_CHAR_RE = re.compile(r"[\u0900-\u0D7F]")
_INDIC_VIRAMAS = ("\u0C4D", "\u0BCD", "\u094D", "\u0D4D", "\u0CCD")

# Preferred bundled OFL fonts inside assets/fonts/, then Windows fallback font filenames
_BUNDLED_TELUGU_FILES = ("NotoSansTelugu-Bold.ttf", "NotoSansTelugu-Medium.ttf", "NotoSerifTelugu-Regular.ttf")
_BUNDLED_ENGLISH_FILES = ("Poppins-Medium.ttf", "Poppins-SemiBold.ttf", "PlayfairDisplay-Italic.ttf")

_FONT_FILE_TO_FAMILY: dict[str, str] = {
    "notosanstelugu-bold.ttf": "Noto Sans Telugu",
    "notosanstelugu-medium.ttf": "Noto Sans Telugu",
    "notoseriftelugu-regular.ttf": "Noto Serif Telugu",
    "poppins-medium.ttf": "Poppins",
    "poppins-semibold.ttf": "Poppins",
    "playfairdisplay-italic.ttf": "Playfair Display",
    "nirmala.ttc": "Nirmala UI",
    "gautami.ttf": "Gautami",
    "notosanstelugu-regular.ttf": "Noto Sans Telugu",
    "segoeui.ttf": "Segoe UI",
    "georgia.ttf": "Georgia",
    "arial.ttf": "Arial",
}

_STYLE_ALIAS_MAP: dict[str, str] = {
    "gold": "gold",
    "pop": "pop",
    "neon": "neon",
    "minimal": "minimal",
    "floating": "gold",
    "karaoke": "gold",
}


def normalize_subtitle_style(style: str | None) -> str:
    """Normalize style name (case-insensitive + Phase 3 aliases) to ``gold|pop|neon|minimal``."""
    raw = str(style or SUBTITLE_STYLE_DEFAULT).strip().lower()
    return _STYLE_ALIAS_MAP.get(raw, SUBTITLE_STYLE_DEFAULT)


def split_telugu_grapheme_clusters(text: str) -> list[str]:
    """Split text into Extended Grapheme Clusters using ``regex`` ``\\X`` without splitting viramas/matras."""
    if not text:
        return []
    try:
        import regex

        return list(regex.findall(r"\X", text))
    except ImportError:
        pass

    clusters: list[str] = []
    cur = ""
    for ch in text:
        if not cur:
            cur = ch
            continue
        prev = cur[-1]
        cat = unicodedata.category(ch)
        if cat.startswith("M") or ch in (*_INDIC_VIRAMAS, "\u200D", "\u200C") or prev in (*_INDIC_VIRAMAS, "\u200D"):
            cur += ch
        else:
            clusters.append(cur)
            cur = ch
    if cur:
        clusters.append(cur)
    return clusters


def has_indic_script(text: str) -> bool:
    from core.indic_text import has_any_indic_script

    return has_any_indic_script(text)


def wrap_telugu_lines(text: str, max_chars_per_line: int = 20, max_lines: int = 2) -> list[str]:
    """Wrap Telugu text into at most ``max_lines`` strictly on word & grapheme boundaries."""
    clean = " ".join(text.strip().split())
    if not clean:
        return []

    words = clean.split(" ")
    if len(words) >= 2 and len(split_telugu_grapheme_clusters(clean)) > max_chars_per_line and max_lines >= 2:
        # Try balanced 2-line split on natural punctuation/middle first
        best_idx: int | None = None
        best_cost = 10**9
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            l_len = len(split_telugu_grapheme_clusters(left))
            r_len = len(split_telugu_grapheme_clusters(right))
            if l_len > max_chars_per_line + 3 or r_len > max_chars_per_line + 3:
                continue
            punct_bonus = -10 if left.endswith((",", ";", "—", "-", "–", "?", "!")) else 0
            cost = abs(l_len - r_len) + punct_bonus
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        if best_idx is not None:
            return [" ".join(words[:best_idx]), " ".join(words[best_idx:])]

    lines: list[str] = []
    current = ""
    for word in words:
        w_clusters = split_telugu_grapheme_clusters(word)
        c_clusters = split_telugu_grapheme_clusters(current) if current else []
        if not current:
            if len(w_clusters) <= max_chars_per_line:
                current = word
            else:
                for start in range(0, len(w_clusters), max_chars_per_line):
                    chunk = "".join(w_clusters[start : start + max_chars_per_line])
                    if len(lines) < max_lines - 1:
                        lines.append(chunk)
                    else:
                        current = (current + chunk) if current else chunk
        elif len(c_clusters) + 1 + len(w_clusters) <= max_chars_per_line:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines:
                break

    if current and len(lines) < max_lines:
        lines.append(current)
    elif current and lines and current not in lines[-1]:
        lines[-1] = f"{lines[-1]} {current}".strip()
    return lines[:max_lines]


def wrap_latin_lines(text: str, max_chars_per_line: int = 28, max_lines: int = 2) -> list[str]:
    """Balanced word-wrapping for Latin lyrics so 2-line cues avoid orphan words."""
    clean = " ".join(text.strip().split())
    if not clean:
        return []
    if len(clean) <= max_chars_per_line or max_lines <= 1:
        return [clean]

    words = clean.split(" ")
    if len(words) <= 1:
        return [clean]

    best_split: int | None = None
    best_balance = 10**9
    for idx in range(1, len(words)):
        left = " ".join(words[:idx])
        right = " ".join(words[idx:])
        if len(left) > max_chars_per_line + 4 or len(right) > max_chars_per_line + 4:
            continue
        punct_bonus = -14 if left.endswith((",", ";", "—", "-", "–", "?", "!")) else 0
        balance_cost = abs(len(left) - len(right)) + punct_bonus
        if balance_cost < best_balance:
            best_balance = balance_cost
            best_split = idx

    if best_split is not None:
        return [" ".join(words[:best_split]), " ".join(words[best_split:])]

    lines: list[str] = []
    current = ""
    for w in words:
        cand = f"{current} {w}".strip() if current else w
        if len(cand) <= max_chars_per_line or not current:
            current = cand
        else:
            lines.append(current)
            current = w
            if len(lines) >= max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    elif current and lines and current not in lines[-1]:
        lines[-1] = f"{lines[-1]} {current}".strip()
    return lines[:max_lines]


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp ``H:MM:SS.cs``."""
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    rem = s - h * 3600
    m = int(rem // 60)
    sec = rem - m * 60
    cs = int(round((sec - int(sec)) * 100))
    sec_i = int(sec)
    if cs >= 100:
        cs = 0
        sec_i += 1
    if sec_i >= 60:
        sec_i = 0
        m += 1
    if m >= 60:
        m = 0
        h += 1
    return f"{h}:{m:02d}:{sec_i:02d}.{cs:02d}"


def resolve_subtitle_fonts(assets_fonts_dir: Path = ASSETS_FONTS_DIR) -> tuple[str, str, str, list[Path]]:
    """Resolve ``(telugu_family, latin_family, italic_family, font_files)``.

    Prefers bundled OFL fonts in ``assets/fonts/``; falls back to Windows Fonts if missing.
    """
    files: list[Path] = []
    te_family = ""
    en_family = ""
    en_italic_family = ""

    if assets_fonts_dir.is_dir():
        for fname in _BUNDLED_TELUGU_FILES:
            fp = assets_fonts_dir / fname
            if fp.is_file() and fp.stat().st_size >= 10_000:
                files.append(fp)
                if not te_family:
                    te_family = _FONT_FILE_TO_FAMILY.get(fname.lower(), "Noto Sans Telugu")
        for fname in _BUNDLED_ENGLISH_FILES:
            fp = assets_fonts_dir / fname
            if fp.is_file() and fp.stat().st_size >= 10_000:
                files.append(fp)
                if not en_family and "poppins" in fname.lower():
                    en_family = _FONT_FILE_TO_FAMILY.get(fname.lower(), "Poppins")
                if not en_italic_family and "playfair" in fname.lower():
                    en_italic_family = _FONT_FILE_TO_FAMILY.get(fname.lower(), "Playfair Display")

    if not te_family:
        te_sys = resolve_font_path(TELUGU_FONT_ORDER, WINDOWS_FONTS_DIR)
        if te_sys is not None:
            files.append(te_sys)
            te_family = _FONT_FILE_TO_FAMILY.get(te_sys.name.lower(), "Nirmala UI")
        else:
            te_family = "Nirmala UI"

    if not en_family:
        en_sys = resolve_font_path(ENGLISH_FONT_ORDER, WINDOWS_FONTS_DIR)
        if en_sys is not None:
            files.append(en_sys)
            en_family = _FONT_FILE_TO_FAMILY.get(en_sys.name.lower(), "Segoe UI")
        else:
            en_family = "Segoe UI"

    if not en_italic_family:
        en_italic_family = en_family

    # Preserve unique paths in order
    unique_files: list[Path] = []
    for f in files:
        if f not in unique_files:
            unique_files.append(f)

    return te_family, en_family, en_italic_family, unique_files


def stage_subtitle_fonts(
    job_dir: Path,
    assets_fonts_dir: Path = ASSETS_FONTS_DIR,
) -> tuple[str, str, str]:
    """Copy bundled/fallback font files into ``job_dir/fonts/`` so ``fontsdir=fonts`` is relative."""
    te_family, en_family, en_italic_family, paths = resolve_subtitle_fonts(assets_fonts_dir)
    fonts_sub = job_dir / "fonts"
    fonts_sub.mkdir(parents=True, exist_ok=True)

    extra_variants: list[Path] = []
    for p in paths:
        low = p.name.lower()
        if low == "segoeui.ttf":
            for v in ("segoeuii.ttf", "segoeuib.ttf", "segoeuisl.ttf"):
                vp = p.parent / v
                if vp.is_file():
                    extra_variants.append(vp)
        elif low == "georgia.ttf":
            for v in ("georgiai.ttf", "georgiab.ttf", "georgiaz.ttf"):
                vp = p.parent / v
                if vp.is_file():
                    extra_variants.append(vp)

    for p in paths + extra_variants:
        dest = fonts_sub / p.name
        if not dest.exists():
            shutil.copy2(p, dest)
    return te_family, en_family, en_italic_family


def _escape_ass_text(text: str) -> str:
    return (text or "").replace("{", "(").replace("}", ")")


def _compute_telugu_font_size(wrapped_lines: list[str], base_size: int = 62) -> int:
    """Auto-shrink Telugu size within 48..66px so max width stays <= 880px."""
    if not wrapped_lines:
        return base_size
    max_clusters = max(len(split_telugu_grapheme_clusters(ln)) for ln in wrapped_lines)
    # Approximate average Telugu glyph width ~ 0.68 * font_size
    if max_clusters <= 14:
        return min(66, max(60, base_size))
    est = int(880 / max(1, max_clusters * 0.70))
    return max(48, min(66, est))


def _split_song_artist(song_title: str) -> tuple[str, str]:
    raw = " ".join((song_title or "").strip().split())
    if " - " in raw:
        song_part, artist_part = raw.split(" - ", 1)
        return song_part.strip(), artist_part.strip()
    return raw, ""


def _beat_pulse_tags(
    phrase_start_s: float,
    phrase_end_s: float,
    beat_times_s: Sequence[float] | None,
) -> str:
    """Generate rate-limited (+2% subtle pulse, >=0.4s apart) \\t tags relative to phrase start."""
    if not beat_times_s:
        return ""
    tags: list[str] = []
    last_beat = -10.0
    for bt in sorted(beat_times_s):
        if bt < phrase_start_s + 0.25 or bt > phrase_end_s - 0.22:
            continue
        if (bt - last_beat) < 0.40:
            continue
        last_beat = bt
        rel_ms = max(160, int(round((bt - phrase_start_s) * 1000)))
        tags.append(
            f"\\t({rel_ms},{rel_ms + 70},\\fscx102\\fscy102)"
            f"\\t({rel_ms + 70},{rel_ms + 170},\\fscx100\\fscy100)"
        )
    return "".join(tags)


def _assign_word_timings_for_lines(
    wrapped_lines: list[str],
    phrase_start_s: float,
    phrase_end_s: float,
    source_words: Sequence[Any] | None = None,
) -> list[tuple[str, int, int, bool, bool]]:
    """Map display words onto phrase-relative millisecond intervals.

    Returns list of ``(token, rel_start_ms, rel_end_ms, is_emphasized, is_line_break_before)``.
    """
    tokens: list[tuple[str, bool]] = []
    for line_idx, line in enumerate(wrapped_lines):
        for w_i, tok in enumerate(line.split()):
            tokens.append((tok, line_idx > 0 and w_i == 0))
    if not tokens:
        return []

    dur_ms = max(400, int(round((phrase_end_s - phrase_start_s) * 1000)))
    n = len(tokens)
    out: list[tuple[str, int, int, bool, bool]] = []

    if source_words and len(source_words) == n:
        for idx, ((tok, br), wt) in enumerate(zip(tokens, source_words)):
            w_s = float(getattr(wt, "start_s", phrase_start_s))
            w_e = float(getattr(wt, "end_s", w_s + 0.2))
            rel_s = max(0, min(dur_ms - 80, int(round((w_s - phrase_start_s) * 1000))))
            rel_e = max(rel_s + 80, min(dur_ms, int(round((w_e - phrase_start_s) * 1000))))
            w_dur = (rel_e - rel_s) / 1000.0
            emp = bool(getattr(wt, "emphasized", False)) or w_dur > 0.6 or (idx == n - 1 and w_dur > 0.4)
            out.append((tok, rel_s, rel_e, emp, br))
        return out

    # Proportional mapping when wrapped tokens differ from raw word count
    span = max(300, dur_ms - 180)
    step = span / max(1, n)
    for idx, (tok, br) in enumerate(tokens):
        rel_s = int(round(60 + idx * step))
        rel_e = int(round(60 + (idx + 1) * step))
        if source_words:
            src_idx = min(len(source_words) - 1, int(idx * len(source_words) / n))
            src_wt = source_words[src_idx]
            w_s = float(getattr(src_wt, "start_s", phrase_start_s + rel_s / 1000.0))
            w_e = float(getattr(src_wt, "end_s", w_s + 0.2))
            rel_s = max(0, min(dur_ms - 80, int(round((w_s - phrase_start_s) * 1000))))
            rel_e = max(rel_s + 80, min(dur_ms, int(round((w_e - phrase_start_s) * 1000))))
        w_dur = (rel_e - rel_s) / 1000.0
        emp = w_dur > 0.6 or (idx == n - 1 and w_dur > 0.4)
        out.append((tok, rel_s, rel_e, emp, br))
    return out


def _build_word_animated_payload(
    style_key: str,
    word_entries: list[tuple[str, int, int, bool, bool]],
    dur_ms: int,
) -> str:
    """Build per-word inline ASS override tags inside one Dialogue event."""
    if not word_entries:
        return ""
    if style_key == "minimal":
        parts = []
        for idx, (tok, _s, _e, _emp, br) in enumerate(word_entries):
            sep = r"\N" if br else (" " if idx > 0 else "")
            parts.append(f"{sep}{_escape_ass_text(tok)}")
        return "".join(parts)

    n = len(word_entries)
    out: list[str] = []

    if style_key == "gold":
        # Unsung 50% white -> active white 100% + warm gold (#F5C76B = &H006BC7F5&) + 100->108->100% pop -> held white (112% gold if emphasized)
        for idx, (tok, t0, t1, emp, br) in enumerate(word_entries):
            sep = r"\N" if br else (" " if idx > 0 else "")
            pop_end = min(dur_ms, t0 + 110)
            settle_end = min(dur_ms, max(pop_end + 60, t0 + 220))
            esc = _escape_ass_text(tok)
            if emp:
                tags = (
                    f"{{\\1a&H80&\\c&H00FFFFFF&\\3c&H006BC7F5&"
                    f"\\t({t0},{pop_end},\\1a&H00&\\c&H006BC7F5&\\fscx114\\fscy114)"
                    f"\\t({pop_end},{settle_end},\\fscx112\\fscy112)}}"
                )
            else:
                after_t = min(dur_ms, max(settle_end + 40, t1))
                tags = (
                    f"{{\\1a&H80&\\c&H00FFFFFF&\\3c&H0008080A&"
                    f"\\t({t0},{pop_end},\\1a&H00&\\c&H006BC7F5&\\fscx108\\fscy108)"
                    f"\\t({pop_end},{settle_end},\\fscx100\\fscy100)"
                    f"\\t({settle_end},{after_t},\\c&H00FFFFFF&)}}"
                )
            out.append(f"{sep}{tags}{esc}")
        return "".join(out)

    if style_key == "pop":
        # Words pop in sequentially (85 -> 106 -> 100%), previous stay visible; final word in accent #F5C76B
        for idx, (tok, t0, _t1, emp, br) in enumerate(word_entries):
            sep = r"\N" if br else (" " if idx > 0 else "")
            esc = _escape_ass_text(tok)
            t_show = max(0, t0)
            t_in = min(dur_ms, t_show + 20)
            t_peak = min(dur_ms, t_show + 120)
            t_settle = min(dur_ms, t_show + 210)
            is_last = idx == n - 1
            color_hex = "&H006BC7F5&" if (is_last or emp) else "&H00FFFFFF&"
            final_scale = 108 if emp else 100
            tags = (
                f"{{\\1a&HFF&\\3a&HFF&\\4a&HFF&\\c{color_hex}"
                f"\\t({t_show},{t_in},\\1a&H00&\\3a&H20&\\4a&H40&\\fscx85\\fscy85)"
                f"\\t({t_in},{t_peak},\\fscx106\\fscy106)"
                f"\\t({t_peak},{t_settle},\\fscx{final_scale}\\fscy{final_scale})}}"
            )
            out.append(f"{sep}{tags}{esc}")
        return "".join(out)

    # neon: crisp white + cyan active flash (&H00FFF000&)
    for idx, (tok, t0, t1, emp, br) in enumerate(word_entries):
        sep = r"\N" if br else (" " if idx > 0 else "")
        esc = _escape_ass_text(tok)
        flash_mid = min(dur_ms, t0 + 90)
        flash_end = min(dur_ms, max(flash_mid + 50, t1))
        peak = 110 if emp else 106
        tags = (
            f"{{\\1a&H35&\\c&H00FFF000&"
            f"\\t({t0},{flash_mid},\\1a&H00&\\c&H00FFFFFF&\\fscx{peak}\\fscy{peak})"
            f"\\t({flash_mid},{flash_end},\\fscx100\\fscy100\\c&H00FFF000&)}}"
        )
        out.append(f"{sep}{tags}{esc}")
    return "".join(out)


def _scrim_event(t_start: str, t_end: str, y_center: int, height: int = 190, layer: int = -1) -> str:
    """Render a soft dark contrast scrim band behind text via ASS vector drawing."""
    y_top = max(250, y_center - height // 2)
    y_bot = min(SAFE_Y_MAX, y_top + height)
    x0 = 40
    x1 = REEL_WIDTH - 40
    return (
        f"Dialogue: {layer},{t_start},{t_end},MinimalText,,0,0,0,,"
        f"{{\\an7\\pos(0,0)\\p1\\1c&H0008080A&\\1a&H55&\\bord0\\shad0\\blur28\\fad(130,220)}}"
        f"m {x0} {y_top} l {x1} {y_top} l {x1} {y_bot} l {x0} {y_bot}"
    )


def render_styled_ass_file(
    blocks: Sequence[Any],
    dest_path: Path,
    style: str = SUBTITLE_STYLE_DEFAULT,
    subpos: str = "below",
    song_title: str = "",
    notitle: bool = False,
    beat_pulse: bool = False,
    beat_times_s: Sequence[float] | None = None,
    backdrop: str = "blur",
    y_center: int | None = None,
    telugu_font_family: str | None = None,
    latin_font_family: str | None = None,
    english_italic_family: str | None = None,
    assets_fonts_dir: Path = ASSETS_FONTS_DIR,
    format_mode: str = "reel",
) -> Path:
    """Generate a UTF-8 ``.ass`` script with styled captions and safe placement."""
    fmt_spec = get_format_spec(format_mode)
    play_w = int(fmt_spec["width"])
    play_h = int(fmt_spec["height"])
    safe_y_min = int(fmt_spec["safe_y_min"])
    safe_y_max = int(fmt_spec["safe_y_max"])

    style_key = normalize_subtitle_style(style)
    raw_pos = str(subpos or "below").strip().lower()
    pos_key = raw_pos if raw_pos in ("over", "float") else "below"

    te_def, en_def, en_it_def, _ = resolve_subtitle_fonts(assets_fonts_dir)
    te_font = telugu_font_family or te_def
    en_font = latin_font_family or en_def
    en_it_font = english_italic_family or en_it_def

    # Placement strictly inside [safe_y_min..safe_y_max]
    default_y = int(round(play_h * 0.60)) if pos_key == "over" else int(round(safe_y_max - 115))
    safe_y = int(y_center) if y_center is not None else default_y
    if pos_key == "below":
        safe_y = max(int(play_h * 0.67), min(safe_y_max - 45, safe_y))
    else:
        safe_y = max(safe_y_min + 60, min(safe_y_max - 50, safe_y))

    center_x = play_w // 2
    margin_l = 90
    margin_r = max(60, play_w - SAFE_X_MAX)

    is_bold_te = -1 if style_key != "minimal" else 0
    is_bold_en = -1 if style_key in ("gold", "pop", "neon") else 0

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_w}
PlayResY: {play_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TeluguMain,{te_font},62,&H00FFFFFF,&H006BC7F5,&H0008080A,&H9008080A,{is_bold_te},0,0,0,100,100,0.4,0,1,2.0,2.0,5,{margin_l},{margin_r},120,1
Style: LatinMain,{en_font},46,&H00FFFFFF,&H006BC7F5,&H0008080A,&H9008080A,{is_bold_en},0,0,0,100,100,0.6,0,1,2.0,2.0,5,{margin_l},{margin_r},120,1
Style: EnglishSub,{en_it_font},40,&H00E8ECEF,&H006BC7F5,&H0008080A,&H8508080A,0,1,0,0,100,100,0.4,0,1,1.8,2.0,5,{margin_l},{margin_r},90,1
Style: MinimalText,{en_font},42,&H00FFFFFF,&H00FFFFFF,&H6008080A,&H7008080A,0,0,0,0,100,100,0.4,0,1,1.2,1.5,5,{margin_l},{margin_r},120,1
Style: TopTitle,{en_font},30,&H4DFFFFFF,&H4DFFFFFF,&H7508080A,&H00000000,1,0,0,0,100,100,5.0,0,1,1.0,1.6,5,{SAFE_X_MIN},{margin_r},60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    # Optional Top Title overlay (0.2s -> 2.4s, y 300-420, replaces drawtext hook when subtitles are ON)
    if not notitle and song_title.strip():
        song_part, artist_part = _split_song_artist(song_title)
        title_line = _escape_ass_text(song_part.upper())
        t0_title = format_ass_time(0.20)
        t1_title = format_ass_time(2.40)
        title_y = safe_y_min + 80
        title_txt = (
            f"{{\\an5\\pos({center_x},{title_y})\\fsp5\\1a&H4D&\\fad(220,300)}}{title_line}"
        )
        events.append(f"Dialogue: 3,{t0_title},{t1_title},TopTitle,,0,0,0,,{title_txt}")
        if artist_part:
            art_escaped = _escape_ass_text(artist_part.upper())
            art_txt = (
                f"{{\\an5\\pos({center_x},{title_y + 48})\\fs22\\fsp4\\1a&H66&\\b0\\fad(220,300)}}{art_escaped}"
            )
            events.append(f"Dialogue: 3,{t0_title},{t1_title},TopTitle,,0,0,0,,{art_txt}")

    for blk_idx, blk in enumerate(blocks):
        s_sec = float(getattr(blk, "start_s", 0.0))
        e_sec = float(getattr(blk, "end_s", 0.0))
        if e_sec <= s_sec:
            continue
        raw_main = str(getattr(blk, "telugu", "") or "").strip()
        raw_en = str(getattr(blk, "english", "") or "").strip()
        if not raw_main and raw_en:
            raw_main, raw_en = raw_en, ""
        if not raw_main:
            continue

        t_start = format_ass_time(s_sec)
        t_end = format_ass_time(e_sec)
        dur_ms = max(400, int(round((e_sec - s_sec) * 1000)))

        is_indic = has_indic_script(raw_main)
        has_sub = bool(raw_en)
        wrapped_main = (
            wrap_telugu_lines(raw_main, max_chars_per_line=20, max_lines=2)
            if is_indic
            else wrap_latin_lines(raw_main, max_chars_per_line=28, max_lines=2)
        )
        te_fs = _compute_telugu_font_size(wrapped_main, base_size=68) if is_indic else 50
        main_style_name = "MinimalText" if style_key == "minimal" else ("TeluguMain" if is_indic else "LatinMain")

        # Keep both primary + English lines cleanly <= safe_y_max
        line_count = len(wrapped_main)
        float_x = center_x
        if pos_key == "float":
            mid_y = (safe_y_min + safe_y_max) // 2 + int(play_h * 0.06)
            float_lanes_y = (mid_y, max(safe_y_min + 120, mid_y - 90), min(safe_y_max - 110, mid_y + 90))
            float_lanes_dx = (0, -22, 22)
            main_y = float_lanes_y[blk_idx % len(float_lanes_y)]
            float_x = center_x + float_lanes_dx[blk_idx % len(float_lanes_dx)]
        elif has_sub:
            main_y = min(safe_y - 26, safe_y_max - (90 if line_count == 1 else 110))
        else:
            main_y = min(safe_y, safe_y_max - (45 if line_count == 1 else 75))
        if pos_key == "below":
            main_y = max(int(play_h * 0.67), main_y)

        # Contrast scrim for 'over' or 'solid' backdrop
        if style_key != "minimal" and (pos_key == "over" or str(backdrop).lower() == "solid"):
            events.append(_scrim_event(t_start, t_end, main_y + (20 if has_sub else 0), height=195 if has_sub else 145))

        word_entries = _assign_word_timings_for_lines(
            wrapped_main,
            phrase_start_s=s_sec,
            phrase_end_s=e_sec,
            source_words=getattr(blk, "words", None),
        )
        fg_payload = _build_word_animated_payload(style_key, word_entries, dur_ms)
        glow_plain = r"\N".join(_escape_ass_text(ln) for ln in wrapped_main)

        beat_tags = _beat_pulse_tags(s_sec, e_sec, beat_times_s) if beat_pulse else ""
        fs_override = f"\\fs{te_fs}" if is_indic else ("\\fs46" if style_key == "minimal" else "\\fs52")
        if style_key == "minimal":
            if pos_key == "float":
                move_tag = f"\\move({float_x},{main_y + 18},{float_x},{main_y - 18},0,{dur_ms})"
            else:
                move_tag = f"\\pos({center_x},{main_y})"
            fg_tags = f"{{\\an5{fs_override}{move_tag}\\fad(160,220){beat_tags}}}"
            events.append(f"Dialogue: 2,{t_start},{t_end},{main_style_name},,0,0,0,,{fg_tags}{fg_payload}")
        else:
            if pos_key == "float":
                entrance = (
                    f"\\move({float_x},{main_y + 20},{float_x},{main_y - 18},0,{dur_ms})"
                    f"\\fad(180,220)\\fscx92\\fscy92\\blur3"
                    f"\\t(0,180,0.6,\\fscx100\\fscy100\\blur0)"
                )
            else:
                entrance = (
                    f"\\move({center_x},{main_y + 14},{center_x},{main_y},0,350)"
                    f"\\fad(130,220)\\fscx90\\fscy90\\blur4"
                    f"\\t(0,150,0.6,\\fscx100\\fscy100\\blur0)"
                )
            if style_key == "neon":
                # Magenta outer glow (Layer 0) + Cyan crisp inner glow (Layer 1) + crisp 2px outline foreground (Layer 2)
                glow0_tags = (
                    f"{{\\an5{fs_override}\\1a&HFF&\\3c&H00D53EFF&\\3a&H99&\\bord10\\blur14\\shad0"
                    f"{entrance}}}"
                )
                glow1_tags = (
                    f"{{\\an5{fs_override}\\1a&HFF&\\3c&H00FFF000&\\3a&H88&\\bord6\\blur9\\shad0"
                    f"{entrance}}}"
                )
                events.append(f"Dialogue: 0,{t_start},{t_end},{main_style_name},,0,0,0,,{glow0_tags}{glow_plain}")
                events.append(f"Dialogue: 1,{t_start},{t_end},{main_style_name},,0,0,0,,{glow1_tags}{glow_plain}")
                fg_tags = f"{{\\an5{fs_override}\\bord2.2\\shad2\\3c&H0008080A&{entrance}{beat_tags}}}"
                events.append(f"Dialogue: 2,{t_start},{t_end},{main_style_name},,0,0,0,,{fg_tags}{fg_payload}")
            else:
                accent_bgr = "&H006BC7F5&"  # #F5C76B
                glow_tags = (
                    f"{{\\an5{fs_override}\\1a&HFF&\\3c{accent_bgr}\\3a&H99&\\bord9\\blur12\\shad0"
                    f"{entrance}}}"
                )
                events.append(f"Dialogue: 0,{t_start},{t_end},{main_style_name},,0,0,0,,{glow_tags}{glow_plain}")
                fg_tags = f"{{\\an5{fs_override}\\bord2\\shad2\\3c&H0008080A&{entrance}{beat_tags}}}"
                events.append(f"Dialogue: 2,{t_start},{t_end},{main_style_name},,0,0,0,,{fg_tags}{fg_payload}")

        if has_sub:
            en_wrapped = wrap_latin_lines(raw_en, max_chars_per_line=34, max_lines=1)
            en_clean = _escape_ass_text(en_wrapped[0] if en_wrapped else raw_en)
            en_y = min(safe_y_max - 24, main_y + (58 if line_count == 1 else 74))
            en_fs = 40
            if style_key == "minimal":
                en_tags = f"{{\\an5\\fs{en_fs}\\pos({center_x},{en_y})\\fad(130,220)\\1c&H00E8ECEF&}}"
            else:
                en_entrance = (
                    f"\\move({center_x},{en_y + 14},{center_x},{en_y},0,350)"
                    f"\\fad(130,220)\\fscx90\\fscy90\\blur4"
                    f"\\t(0,150,0.6,\\fscx100\\fscy100\\blur0)"
                )
                en_glow_col = "&H00FFF000&" if style_key == "neon" else "&H006BC7F5&"
                en_glow_tags = (
                    f"{{\\an5\\fs{en_fs}\\1a&HFF&\\3c{en_glow_col}\\3a&HA6&\\bord6\\blur10\\shad0"
                    f"{en_entrance}}}"
                )
                events.append(f"Dialogue: 0,{t_start},{t_end},EnglishSub,,0,0,0,,{en_glow_tags}{en_clean}")
                en_tags = f"{{\\an5\\fs{en_fs}\\bord1.8\\shad2{en_entrance}{beat_tags}}}"
            events.append(f"Dialogue: 2,{t_start},{t_end},EnglishSub,,0,0,0,,{en_tags}{en_clean}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return dest_path


@functools.lru_cache(maxsize=1)
def run_subtitle_selftest(save_png_path: Path = SUBTITLE_SELFTEST_PNG) -> tuple[bool, str]:
    """Render a Telugu + English sample through FFmpeg ``ass`` filter with bundled fonts.

    Verifies HarfBuzz shaping renders visible non-blank pixels and saves ``logs/subtitle_selftest.png``.
    """
    from dataclasses import dataclass

    @dataclass
    class _SampleCue:
        telugu: str
        english: str
        start_s: float
        end_s: float
        words: list[Any] | None = None

    sample = [_SampleCue("నమస్తే తెలుగు", "Golden moonlight", 0.0, 1.5)]
    try:
        with job_temp_dir("ass_selftest") as job_dir:
            te_fam, en_fam, en_it_fam = stage_subtitle_fonts(job_dir)
            ass_path = job_dir / "selftest.ass"
            render_styled_ass_file(
                sample,
                ass_path,
                style="gold",
                subpos="below",
                y_center=960,
                notitle=True,
                telugu_font_family=te_fam,
                latin_font_family=en_fam,
                english_italic_family=en_it_fam,
            )
            save_png_path.parent.mkdir(parents=True, exist_ok=True)
            cmd_png = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=black:s={REEL_WIDTH}x{REEL_HEIGHT}:d=1.0",
                "-vf",
                "ass=filename=selftest.ass:fontsdir=fonts",
                "-ss",
                "0.45",
                "-frames:v",
                "1",
                str(save_png_path.resolve()),
            ]
            proc_png = subprocess.run(
                cmd_png,
                cwd=str(job_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                shell=False,
            )
            if proc_png.returncode != 0:
                err = proc_png.stderr.decode("utf-8", errors="replace")
                return False, f"FFmpeg ass self-test failed: {err}"

            cmd_raw = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(save_png_path.resolve()),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            proc_raw = subprocess.run(
                cmd_raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
                shell=False,
            )
            arr = np.frombuffer(proc_raw.stdout, dtype=np.uint8)
            if arr.size == 0 or int(np.max(arr)) < 35:
                return False, "Subtitle self-test produced blank output (check libass/HarfBuzz and fonts)."
            return True, f"OK ({te_fam} / {en_fam})"
    except Exception as exc:
        return False, f"Subtitle self-test error: {exc}"
