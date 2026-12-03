"""Caption, hashtag, and output metadata helpers for meherr-reel-studio."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from config.constants import HISTORY_MAX_ITEMS, HISTORY_PATH
from core.ffmpeg_utils import format_timestamp

logger = logging.getLogger("meherr_reel_studio.captions")

_NICHE_TAGS = [
    "#meherr",
    "#darkaesthetic",
    "#midnightthoughts",
    "#quietluxury",
    "#cinematicreels",
    "#moodyvisuals",
    "#slowcinema",
]
_MID_TAGS = [
    "#aestheticreels",
    "#deepquotes",
    "#latenightvibes",
    "#poeticvisuals",
    "#filmic",
    "#darkcinema",
    "#visualstorytelling",
]
_BROAD_TAGS = [
    "#reels",
    "#reelsinstagram",
    "#explore",
    "#cinematography",
    "#poetry",
    "#mood",
]

_YT_NICHE_TAGS = [
    "#meherr",
    "#darkcinema",
    "#telugucinema",
    "#filmvisuals",
    "#moodyedit",
    "#cinematicedit",
    "#visualpoetry",
]
_YT_MID_TAGS = [
    "#cinematicreels",
    "#filmedits",
    "#aestheticedit",
    "#musicvisuals",
    "#movieframes",
    "#slowburn",
    "#indianfilm",
]
_YT_BROAD_TAGS = [
    "#reels",
    "#reelsinstagram",
    "#cinema",
    "#explorepage",
    "#editing",
    "#vibes",
]


def _pick_hashtags(niche: list[str], mid: list[str], broad: list[str], count: int = 18) -> list[str]:
    combined = niche[:7] + mid[:7] + broad[:6]
    seen: set[str] = set()
    unique: list[str] = []
    for tag in combined:
        low = tag.lower()
        if low not in seen:
            seen.add(low)
            unique.append(tag)
    return unique[: max(15, min(20, count))]


def generate_silent_caption_text(
    quote: str,
    author: str = "",
    song_name: str = "",
    song_notes: str = "",
    suggested_start_s: float = 0.0,
) -> str:
    """Build caption.txt content with 3 caption variants, 15-20 hashtags, and music hint."""
    clean_quote = quote.strip()
    first_line = clean_quote.splitlines()[0].strip() if clean_quote else "Stillness speaks."
    byline = f" — {author.strip()}" if author.strip() else ""

    short_caption = f"{first_line}{byline}"
    poetic_caption = (
        f"{clean_quote}{byline}\n\n"
        "Some frames aren't meant to be rushed. Save this for the quiet hours."
    )
    cta_caption = (
        f"{first_line}{byline}\n\n"
        "Send this to someone who needs a quiet moment tonight. Save & follow @meherr.verse."
    )

    tags = _pick_hashtags(_NICHE_TAGS, _MID_TAGS, _BROAD_TAGS, count=18)
    song_display = song_name.strip() or "<search song in Instagram>"
    start_hint = format_timestamp(suggested_start_s)

    lines = [
        "=== QUOTE ===",
        f"{clean_quote}{byline}",
        "",
        "=== CAPTION VARIANT 1 (SHORT) ===",
        short_caption,
        "",
        "=== CAPTION VARIANT 2 (POETIC) ===",
        poetic_caption,
        "",
        "=== CAPTION VARIANT 3 (CTA) ===",
        cta_caption,
        "",
        "=== HASHTAGS (18) ===",
        " ".join(tags),
        "",
        "=== INSTAGRAM AUDIO HINT ===",
        f"In Instagram, search '{song_display}' and start the music at ~{start_hint}",
    ]
    if song_notes.strip():
        lines.append(f"Notes: {song_notes.strip()}")
    lines.append("")
    return "\n".join(lines)


def generate_youtube_caption_text(
    title: str,
    song_name: str,
    music_start_s: float,
    music_end_s: float,
    music_source: str,
    confidence: float,
    hook_text: str = "",
) -> str:
    """Build caption.txt for YouTube Reel exports with music timing hint."""
    song_clean = song_name.strip() or title.strip()
    start_str = format_timestamp(music_start_s)
    end_str = format_timestamp(music_end_s)

    short_caption = hook_text.strip() if hook_text.strip() else f"{song_clean}."
    poetic_caption = (
        f"{short_caption}\n\n"
        "Cut to the stillness between frames. Watch till the final hold."
    )
    cta_caption = (
        f"{short_caption}\n\n"
        "Which frame hit hardest? Save this reel & follow @meherr.verse for more dark cuts."
    )
    tags = _pick_hashtags(_YT_NICHE_TAGS, _YT_MID_TAGS, _YT_BROAD_TAGS, count=18)

    lines = [
        "=== SOURCE TITLE ===",
        title.strip(),
        "",
        "=== INSTAGRAM AUDIO HINT ===",
        f"In Instagram, search '{song_clean}' and start the music at ~{start_str}",
        f"Suggested window: {start_str} - {end_str} | source: {music_source} | confidence: {confidence:.2f}",
        "",
        "=== CAPTION VARIANT 1 (SHORT) ===",
        short_caption,
        "",
        "=== CAPTION VARIANT 2 (POETIC) ===",
        poetic_caption,
        "",
        "=== CAPTION VARIANT 3 (CTA) ===",
        cta_caption,
        "",
        "=== HASHTAGS (18) ===",
        " ".join(tags),
        "",
    ]
    return "\n".join(lines)


@dataclass(slots=True)
class OneTapCaptionBundle:
    """Structured captions, hashtags, and metadata text for caption.txt & Telegram."""

    short_caption: str
    poetic_caption: str
    cta_caption: str
    hashtags: list[str]
    hashtags_line: str
    song_display: str
    trimmed_range: str
    full_text: str


def format_clip_clock(seconds: float, force_hours: bool = False) -> str:
    """Format seconds as ``MM:SS`` or ``H:MM:SS`` when video exceeds 1 hour."""
    total_int = max(0, int(round(float(seconds))))
    hours = total_int // 3600
    rem = total_int % 3600
    minutes = rem // 60
    secs = rem % 60
    if force_hours or hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_one_tap_caption_bundle(
    title: str,
    song_artist: str,
    url: str,
    start_s: float,
    end_s: float,
    source: str,
    video_duration_s: float = 0.0,
    hook_text: str = "",
) -> OneTapCaptionBundle:
    """Build 3 caption variants, 15-20 hashtags, Instagram song hint, trim range, and URL."""
    song_clean = song_artist.strip() or title.strip() or "Unknown Track"
    force_hours = video_duration_s > 3600.0
    start_str = format_clip_clock(start_s, force_hours=force_hours)
    end_str = format_clip_clock(end_s, force_hours=force_hours)
    trimmed_str = f"{start_str} - {end_str} ({source})"

    base_line = hook_text.strip() if hook_text.strip() else song_clean
    short_caption = f"{base_line}." if not base_line.endswith((".", "!", "?")) else base_line
    poetic_caption = (
        f"{base_line}\n"
        "Some frames hit differently in the quiet hours."
    )
    cta_caption = (
        f"{base_line}\n\n"
        "Save this reel & follow @meherr.verse for more dark edits."
    )

    tags = _pick_hashtags(_YT_NICHE_TAGS, _YT_MID_TAGS, _YT_BROAD_TAGS, count=18)
    hashtags_line = " ".join(tags)

    lines = [
        "=== CAPTION VARIANT 1 (SHORT) ===",
        short_caption,
        "",
        "=== CAPTION VARIANT 2 (POETIC) ===",
        poetic_caption,
        "",
        "=== CAPTION VARIANT 3 (CTA) ===",
        cta_caption,
        "",
        f"=== HASHTAGS ({len(tags)}) ===",
        hashtags_line,
        "",
        "=== INSTAGRAM & SOURCE DETAILS ===",
        f"Song to search in Instagram: {song_clean}",
        f"Trimmed from: {trimmed_str}",
        f"Source URL: {url}",
        "",
    ]
    return OneTapCaptionBundle(
        short_caption=short_caption,
        poetic_caption=poetic_caption,
        cta_caption=cta_caption,
        hashtags=tags,
        hashtags_line=hashtags_line,
        song_display=song_clean,
        trimmed_range=trimmed_str,
        full_text="\n".join(lines),
    )


def load_history(path: Path = HISTORY_PATH) -> list[dict[str, Any]]:
    """Return the last N exported reel records."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data[:HISTORY_MAX_ITEMS]
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read history %s: %s", path, exc)
    return []


def record_history_entry(
    entry: dict[str, Any],
    path: Path = HISTORY_PATH,
    max_items: int = HISTORY_MAX_ITEMS,
) -> list[dict[str, Any]]:
    """Prepend a reel export record to ``history.json`` and keep last 10 items."""
    path.parent.mkdir(parents=True, exist_ok=True)
    items = load_history(path)
    stamped = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **entry,
    }
    updated = [stamped] + [item for item in items if item.get("video_path") != stamped.get("video_path")]
    updated = updated[:max_items]
    path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return updated
