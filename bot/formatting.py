"""Message formatting, YouTube URL extraction, override parsing, and error mapping."""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from config.constants import GRAIN_MAX, GRAIN_MIN
from core.captions import format_clip_clock
from core.ffmpeg_utils import FFmpegError, JobCancelledError, parse_timestamp
from core.youtube_clipper import (
    AgeRestrictedError,
    GeoBlockedError,
    LiveStreamError,
    NetworkAccessError,
    NoUsableStreamError,
    OutdatedYtDlpError,
    PrivateVideoError,
    VideoTooLongError,
    VideoUnavailableError,
)

# Match YouTube watch, youtu.be, shorts, m.youtube.com, music.youtube.com URLs
_YT_URL_RE = re.compile(
    r"https?://(?:www\.|m\.|music\.)?"
    r"(?:youtube\.com/(?:watch\?[^\s<>\"']+|shorts/[A-Za-z0-9_-]{6,}[^\s<>\"']*)|"
    r"youtu\.be/[A-Za-z0-9_-]{6,}[^\s<>\"']*)",
    re.IGNORECASE,
)

_TRAILING_PUNCT = ".,;:!?)]}>\"'"
_DURATION_TOKEN_RE = re.compile(r"^(20|30|45)s$", re.IGNORECASE)
_ANY_DURATION_TOKEN_RE = re.compile(r"^([1-5]\d|60)s$", re.IGNORECASE)
_GRAIN_TOKEN_RE = re.compile(r"^grain=(\d+)$", re.IGNORECASE)
_START_TOKEN_RE = re.compile(r"^start=([0-9:.]+)$", re.IGNORECASE)
_STYLE_TOKEN_RE = re.compile(r"^style=(gold|pop|neon|minimal)$", re.IGNORECASE)
_SUBPOS_TOKEN_RE = re.compile(r"^subpos=(below|over|float)$", re.IGNORECASE)
_OFFSET_TOKEN_RE = re.compile(r"^offset=([+-]?\d+(?:\.\d+)?)$", re.IGNORECASE)
_LOOK_TOKEN_RE = re.compile(r"^(?:look|preset)=([A-Za-z0-9_-]+)$", re.IGNORECASE)
_LANG_TOKEN_RE = re.compile(r"^(?:lang|script|fmt)=([A-Za-z_-]+)$", re.IGNORECASE)
_KNOWN_OVERRIDE_TOKEN_RE = re.compile(
    r"^(?:(?:[1-5]\d|60)s|solid|blur|nohook|loop|subs!?|nosubs|pick|autopick|nopick|beat|notitle|"
    r"beatzoom|nobeatzoom|viz|visualizer|noviz|portrait|smartcrop|nocovertext|covertext|float|"
    r"charzoom|nocharzoom|slowmo|noslowmo|reverb|noreverb|"
    r"reel|post|square|9:16|4:5|1:1|"
    r"(?:look|preset)=[A-Za-z0-9_-]+|(?:lang|script|fmt)=[A-Za-z_-]+|"
    r"grain=\d+|start=[0-9:.]+|style=(?:gold|pop|neon|minimal)|subpos=(?:below|over|float)|"
    r"offset=[+-]?\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)


class DiskSpaceError(RuntimeError):
    """Raised when free disk space is below the required minimum."""


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the canonical YouTube video ID from watch, shorts, youtu.be, or music URLs."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None

    host = (parsed.hostname or "").lower()
    if host.startswith(("www.", "m.", "music.")):
        host = host.split(".", 1)[1]

    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid if len(vid) >= 6 else None

    if host == "youtube.com":
        path = parsed.path.rstrip("/")
        if path == "/watch":
            qs = parse_qs(parsed.query)
            vals = qs.get("v")
            if vals and len(vals[0]) >= 6:
                return vals[0]
        elif path.startswith("/shorts/"):
            parts = path.split("/")
            if len(parts) >= 3 and len(parts[2]) >= 6:
                return parts[2]
    return None


def extract_first_youtube_url(text: str) -> tuple[str | None, str]:
    """Extract the FIRST valid YouTube video URL and return ``(url, remaining_text)``."""
    if not text:
        return None, ""

    for match in _YT_URL_RE.finditer(text):
        raw_url = match.group(0).rstrip(_TRAILING_PUNCT)
        if extract_youtube_video_id(raw_url) is None:
            continue
        before = text[: match.start()].strip()
        after = text[match.start() + len(raw_url) :].strip()
        remaining = " ".join(p for p in (before, after) if p)
        return raw_url, remaining

    return None, text.strip()


def extract_url_and_lyrics(text: str) -> tuple[str | None, str, str]:
    """Extract ``(url, override_text, lyrics_text)`` from a single- or multi-line message.

    Any non-empty lines below the line containing the YouTube URL are treated as pasted lyrics
    (turning subtitles ON in lyrics mode) unless all tokens on that line are known overrides.
    """
    if not text:
        return None, "", ""

    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    url_line_idx = -1
    found_url: str | None = None
    first_rem = ""

    for idx, ln in enumerate(lines):
        u, rem = extract_first_youtube_url(ln)
        if u:
            found_url = u
            url_line_idx = idx
            first_rem = rem
            break

    if not found_url:
        return None, text.strip(), ""

    extra_override_parts = [first_rem] if first_rem else []
    lyric_lines: list[str] = []
    in_lyrics = False
    for ln in lines[url_line_idx + 1 :]:
        stripped = ln.strip()
        if not in_lyrics:
            if not stripped:
                continue
            toks = _tokenize_with_quotes(stripped)
            if toks and all(
                _KNOWN_OVERRIDE_TOKEN_RE.match(t) or t.lower().startswith("hook=") for t in toks
            ):
                extra_override_parts.append(stripped)
                continue
            in_lyrics = True
            lyric_lines.append(stripped)
        else:
            lyric_lines.append(ln.rstrip())

    lyrics_text = "\n".join(lyric_lines).strip()
    return found_url, " ".join(extra_override_parts).strip(), lyrics_text


def _tokenize_with_quotes(text: str) -> list[str]:
    """Split text into whitespace tokens while preserving quoted segments like hook=\"a b\"."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        buf: list[str] = []
        quote_char: str | None = None
        while i < n:
            ch = text[i]
            if quote_char is not None:
                if ch == quote_char:
                    quote_char = None
                else:
                    buf.append(ch)
            elif ch in ('"', "'"):
                quote_char = ch
            elif ch.isspace():
                break
            else:
                buf.append(ch)
            i += 1
        tok = "".join(buf)
        if tok:
            tokens.append(tok)
    return tokens


def parse_overrides(text: str) -> dict[str, Any]:
    """Leniently parse user overrides after a YouTube link, ignoring unknown words.

    Supports: ``20s``/``30s``/``45s``, ``solid``/``blur``, ``grain=NN`` (6-24),
    ``hook=Your text``, ``nohook``, ``loop``, ``subs``/``nosubs``, ``start=MM:SS``.
    """
    overrides: dict[str, Any] = {}
    if not text or not text.strip():
        return overrides

    tokens = _tokenize_with_quotes(text)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()

        m_dur = _DURATION_TOKEN_RE.match(tok) or _ANY_DURATION_TOKEN_RE.match(tok)
        if m_dur:
            overrides["duration"] = int(m_dur.group(1))
            i += 1
            continue

        if low in ("solid", "blur"):
            overrides["backdrop"] = low
            i += 1
            continue

        if low == "nohook":
            overrides["nohook"] = True
            i += 1
            continue

        if low == "loop":
            overrides["loop"] = True
            i += 1
            continue

        if low == "subs":
            overrides["subs"] = True
            i += 1
            continue

        if low == "subs!":
            overrides["subs"] = True
            overrides["force_subs"] = True
            i += 1
            continue

        if low == "nosubs":
            overrides["subs"] = False
            i += 1
            continue

        if low == "beat":
            overrides["beat"] = True
            i += 1
            continue

        if low == "notitle":
            overrides["notitle"] = True
            i += 1
            continue

        if low in ("beatzoom", "nobeatzoom"):
            overrides["beat_zoom"] = low == "beatzoom"
            i += 1
            continue

        if low in ("viz", "visualizer", "noviz"):
            overrides["visualizer"] = low != "noviz"
            i += 1
            continue

        if low in ("portrait", "smartcrop"):
            overrides["smart_crop"] = True
            i += 1
            continue

        if low in ("nocovertext", "covertext"):
            overrides["nocovertext"] = low == "nocovertext"
            i += 1
            continue

        if low in ("reel", "9:16"):
            overrides["format_mode"] = "reel"
            i += 1
            continue

        if low in ("post", "4:5"):
            overrides["format_mode"] = "post"
            i += 1
            continue

        if low in ("square", "1:1"):
            overrides["format_mode"] = "square"
            i += 1
            continue

        if low in ("charzoom", "nocharzoom"):
            overrides["char_zoom"] = low == "charzoom"
            i += 1
            continue

        if low in ("slowmo", "noslowmo"):
            overrides["slowmo"] = low == "slowmo"
            i += 1
            continue

        if low in ("reverb", "noreverb"):
            overrides["reverb"] = low == "reverb"
            i += 1
            continue

        m_look = _LOOK_TOKEN_RE.match(tok)
        if m_look:
            overrides["look"] = m_look.group(1).lower()
            i += 1
            continue

        m_lang = _LANG_TOKEN_RE.match(tok)
        if m_lang:
            overrides["text_format"] = m_lang.group(1).lower()
            i += 1
            continue

        if low.startswith("quote="):
            q_val = tok[6:].strip()
            if q_val:
                overrides["quote_text"] = q_val
                overrides["subs"] = False
            i += 1
            continue

        m_style = _STYLE_TOKEN_RE.match(tok)
        if m_style:
            overrides["sub_style"] = m_style.group(1).lower()
            i += 1
            continue

        m_pos = _SUBPOS_TOKEN_RE.match(tok)
        if m_pos:
            overrides["sub_pos"] = m_pos.group(1).lower()
            i += 1
            continue

        if low == "float":
            overrides["sub_pos"] = "float"
            overrides["subs"] = True
            i += 1
            continue

        m_off = _OFFSET_TOKEN_RE.match(tok)
        if m_off:
            try:
                off_val = max(-3.0, min(3.0, float(m_off.group(1))))
                overrides["sub_offset"] = round(off_val, 3)
            except ValueError:
                pass
            i += 1
            continue

        if low == "pick":
            overrides["pick"] = True
            i += 1
            continue

        if low in ("autopick", "nopick"):
            overrides["pick"] = False
            i += 1
            continue

        m_grain = _GRAIN_TOKEN_RE.match(tok)
        if m_grain:
            val = int(m_grain.group(1))
            overrides["grain"] = max(GRAIN_MIN, min(GRAIN_MAX, val))
            i += 1
            continue

        m_start = _START_TOKEN_RE.match(tok)
        if m_start:
            try:
                parsed_t = parse_timestamp(m_start.group(1))
                if parsed_t is not None:
                    overrides["start"] = parsed_t
            except ValueError:
                pass
            i += 1
            continue

        if low.startswith("hook="):
            first_part = tok[5:]
            # If the user quoted it (e.g. hook="Text with spaces"), first_part already holds spaces
            if " " in first_part:
                overrides["hook_text"] = first_part.strip()
                i += 1
                continue
            hook_words = [first_part] if first_part else []
            j = i + 1
            while j < len(tokens):
                nxt = tokens[j]
                if nxt.lower().startswith("hook=") or _KNOWN_OVERRIDE_TOKEN_RE.match(nxt):
                    break
                hook_words.append(nxt)
                j += 1
            hook_val = " ".join(w for w in hook_words if w).strip()
            if hook_val:
                overrides["hook_text"] = hook_val
            i = j
            continue

        # Ignore unknown words leniently
        i += 1

    return overrides


def format_caption_only_html(caption_text: str) -> str:
    """Format MESSAGE 2: caption alone inside one <pre><code> block."""
    cap = caption_text.strip()
    if len(cap) > 4000:
        cap = cap[:3995].rstrip() + "..."
    escaped = html.escape(cap, quote=False)
    return f"<pre><code>{escaped}</code></pre>"


def format_hashtags_only_html(hashtags_line: str) -> str:
    """Format MESSAGE 3: hashtags alone inside one <pre><code> block."""
    tags = hashtags_line.strip()
    if len(tags) > 4000:
        tags = tags[:4000].rstrip()
    escaped = html.escape(tags, quote=False)
    return f"<pre><code>{escaped}</code></pre>"


def format_timeframe_message(
    song: str,
    start_s: float,
    end_s: float,
    source: str,
    video_duration_s: float = 0.0,
    subtitles_status: str = "off",
    option_index: int = 1,
    total_options: int = 5,
    show_option_line: bool = False,
) -> str:
    """Format MESSAGE 4 (plain text): Song, Trimmed from, Subtitles status, and optional Option N of M."""
    force_hours = video_duration_s > 3600.0 or start_s >= 3600.0 or end_s >= 3600.0
    start_str = format_clip_clock(start_s, force_hours=force_hours)
    end_str = format_clip_clock(end_s, force_hours=force_hours)
    sub_line = (subtitles_status or "off").strip()
    sub_row = sub_line if sub_line.lower().startswith("subtitles ") else f"Subtitles: {sub_line}"
    lines = [
        f"Song: {song.strip() or 'Unknown'}",
        f"Trimmed from: {start_str} - {end_str} ({source})",
        sub_row,
    ]
    if show_option_line:
        lines.append(f"Option {option_index} of {max(1, total_options)}")
    return "\n".join(lines)


def format_user_error(exc: Exception) -> str:
    """Translate internal exceptions into clear plain-language Telegram messages."""
    if isinstance(exc, JobCancelledError):
        return "Job cancelled."
    if isinstance(exc, DiskSpaceError):
        return str(exc)
    if isinstance(exc, PrivateVideoError):
        return "Cannot process: this YouTube video is private."
    if isinstance(exc, AgeRestrictedError):
        return "Cannot process: this video is age-restricted and requires YouTube sign-in."
    if isinstance(exc, GeoBlockedError):
        return "Cannot process: this video is geo-blocked in this region."
    if isinstance(exc, VideoUnavailableError):
        return "Cannot process: this video was removed, is unavailable, or is members-only."
    if isinstance(exc, LiveStreamError):
        return "Cannot process: live streams and upcoming premieres are not supported."
    if isinstance(exc, VideoTooLongError):
        return f"Cannot process: {exc}"
    if isinstance(exc, NoUsableStreamError):
        msg = str(exc)
        return f"Cannot process: {msg}" if "usable" in msg.lower() else f"Cannot process: no usable video stream ({msg})."
    if isinstance(exc, OutdatedYtDlpError):
        return "YouTube blocked extraction (yt-dlp may be outdated). Run /updateytdlp and try again."
    if isinstance(exc, NetworkAccessError):
        return "Network error contacting YouTube (retried 3 times). Please try again shortly."
    if isinstance(exc, FFmpegError):
        last_line = ""
        if exc.stderr:
            lines = [ln.strip() for ln in exc.stderr.splitlines() if ln.strip()]
            if lines:
                last_line = f" ({lines[-1][:140]})"
        return f"Render failed in FFmpeg{last_line}. Details are saved in logs/bot.log."
    return f"Job failed: {str(exc)[:220]}"
