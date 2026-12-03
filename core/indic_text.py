"""Multi-script Indic detection and Romanized transliteration (Telugu, Hindi, Tamil, Malayalam)."""

from __future__ import annotations

import re

# Unicode script blocks for Telugu, Devanagari (Hindi), Tamil, Malayalam
_INDIC_ANY_RE = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0D00-\u0D7F]")
_SCRIPT_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("hi", re.compile(r"[\u0900-\u097F]")),
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),
)

TEXT_FORMATS: dict[str, tuple[str | None, bool, str]] = {
    "auto": (None, False, "Auto"),
    "te": ("te", False, "తెలుగు"),
    "te_en": ("te", True, "Te→En"),
    "hi": ("hi", False, "हिन्दी"),
    "hi_en": ("hi", True, "Hi→En"),
    "ta": ("ta", False, "தமிழ்"),
    "ta_en": ("ta", True, "Ta→En"),
    "ml": ("ml", False, "മലയാളം"),
    "ml_en": ("ml", True, "Ml→En"),
    "en": ("en", False, "English"),
}

_FORMAT_ALIASES: dict[str, str] = {
    "telugu": "te",
    "pure_telugu": "te",
    "tanglish": "te_en",
    "telugu_en": "te_en",
    "te-en": "te_en",
    "hindi": "hi",
    "pure_hindi": "hi",
    "hinglish": "hi_en",
    "hindi_en": "hi_en",
    "hi-en": "hi_en",
    "tamil": "ta",
    "malayalam": "ml",
    "english": "en",
}


def normalize_text_format(fmt: str | None) -> str:
    """Normalize a ``text_format`` key to one of ``TEXT_FORMATS``."""
    raw = str(fmt or "auto").strip().lower().replace(" ", "_")
    raw = _FORMAT_ALIASES.get(raw, raw)
    return raw if raw in TEXT_FORMATS else "auto"


def parse_text_format_spec(fmt: str | None) -> tuple[str | None, bool]:
    """Return ``(whisper_language_override, transliterate_to_latin)`` for ``fmt``."""
    key = normalize_text_format(fmt)
    lang, translit, _label = TEXT_FORMATS[key]
    return lang, translit


def has_any_indic_script(text: str) -> bool:
    """Return ``True`` if ``text`` contains Telugu, Devanagari, Tamil, or Malayalam characters."""
    return bool(_INDIC_ANY_RE.search(text or ""))


def detect_indic_script(text: str) -> str:
    """Return dominant Indic script code (``te|hi|ta|ml``) or ``""``."""
    s = text or ""
    for code, pat in _SCRIPT_RES:
        if pat.search(s):
            return code
    return ""


# ---------------------------------------------------------------------------
# Phonetic Unicode -> Latin transliteration tables (Telugu, Hindi, Tamil, Malayalam)
# ---------------------------------------------------------------------------

def _build_script_tables(base: int, is_tamil: bool = False) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    """Build (vowels, consonants, matras, signs) for an Indic Unicode block starting at ``base``."""
    vowels = {
        chr(base + 0x05): "a",
        chr(base + 0x06): "aa",
        chr(base + 0x07): "i",
        chr(base + 0x08): "ee",
        chr(base + 0x09): "u",
        chr(base + 0x0A): "oo",
        chr(base + 0x0B): "ru",
        chr(base + 0x0E): "e",
        chr(base + 0x0F): "e",
        chr(base + 0x10): "ai",
        chr(base + 0x12): "o",
        chr(base + 0x13): "o",
        chr(base + 0x14): "au",
    }
    consonants = {
        chr(base + 0x15): "k",
        chr(base + 0x16): "kh",
        chr(base + 0x17): "g",
        chr(base + 0x18): "gh",
        chr(base + 0x19): "ng",
        chr(base + 0x1A): "ch",
        chr(base + 0x1B): "chh",
        chr(base + 0x1C): "j",
        chr(base + 0x1D): "jh",
        chr(base + 0x1E): "ny",
        chr(base + 0x1F): "t",
        chr(base + 0x20): "th",
        chr(base + 0x21): "d",
        chr(base + 0x22): "dh",
        chr(base + 0x23): "n",
        chr(base + 0x24): "t",
        chr(base + 0x25): "th",
        chr(base + 0x26): "d",
        chr(base + 0x27): "dh",
        chr(base + 0x28): "n",
        chr(base + 0x29): "n",
        chr(base + 0x2A): "p",
        chr(base + 0x2B): "ph",
        chr(base + 0x2C): "b",
        chr(base + 0x2D): "bh",
        chr(base + 0x2E): "m",
        chr(base + 0x2F): "y",
        chr(base + 0x30): "r",
        chr(base + 0x31): "r",
        chr(base + 0x32): "l",
        chr(base + 0x33): "l",
        chr(base + 0x34): "zh" if is_tamil else "l",
        chr(base + 0x35): "v",
        chr(base + 0x36): "sh",
        chr(base + 0x37): "sh",
        chr(base + 0x38): "s",
        chr(base + 0x39): "h",
    }
    matras = {
        chr(base + 0x3E): "aa",
        chr(base + 0x3F): "i",
        chr(base + 0x40): "ee",
        chr(base + 0x41): "u",
        chr(base + 0x42): "oo",
        chr(base + 0x43): "ru",
        chr(base + 0x46): "e",
        chr(base + 0x47): "e",
        chr(base + 0x48): "ai",
        chr(base + 0x4A): "o",
        chr(base + 0x4B): "o",
        chr(base + 0x4C): "au",
    }
    signs = {
        chr(base + 0x01): "n",
        chr(base + 0x02): "m",
        chr(base + 0x03): "h",
    }
    return vowels, consonants, matras, signs


_BLOCK_TABLES: list[tuple[int, dict[str, str], dict[str, str], dict[str, str], dict[str, str], str]] = []
for _base, _is_ta in ((0x0900, False), (0x0B80, True), (0x0C00, False), (0x0D00, False)):
    _v, _c, _m, _s = _build_script_tables(_base, is_tamil=_is_ta)
    # Extra Devanagari nukta/common forms
    if _base == 0x0900:
        _c.update({"\u0958": "q", "\u0959": "kh", "\u095A": "gh", "\u095B": "z", "\u095C": "d", "\u095D": "dh", "\u095E": "f", "\u095F": "y"})
    _BLOCK_TABLES.append((_base, _v, _c, _m, _s, chr(_base + 0x4D)))


def transliterate_indic_to_latin(text: str) -> str:
    """Transliterate Telugu, Hindi (Devanagari), Tamil, or Malayalam text into readable Latin."""
    if not text or not has_any_indic_script(text):
        return text

    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        code = ord(ch)
        matched = False
        for base, vowels, consonants, matras, signs, virama in _BLOCK_TABLES:
            if not (base <= code <= base + 0x7F):
                continue
            matched = True
            if ch in vowels:
                out.append(vowels[ch])
            elif ch in consonants:
                c_lat = consonants[ch]
                j = i + 1
                if j < n and text[j] == "\u093C":  # Devanagari nukta (preserve base+nukta, check following vowel)
                    j += 1
                    i += 1
                nxt = text[j] if j < n else ""
                if nxt == virama:
                    out.append(c_lat)
                    i += 1
                elif nxt in matras:
                    out.append(c_lat + matras[nxt])
                    i += 1
                else:
                    # Inherent 'a' vowel (omit trailing schwa at word end in Hindi)
                    is_word_end = (j >= n) or text[j].isspace() or (not (base <= ord(text[j]) <= base + 0x7F))
                    if base == 0x0900 and is_word_end and len(out) > 0:
                        out.append(c_lat)
                    else:
                        out.append(c_lat + "a")
            elif ch in signs:
                if base == 0x0900 and ch == chr(base + 0x02):
                    nxt_ch = text[i + 1] if i + 1 < n else ""
                    out.append("m" if nxt_ch in ("\u092A", "\u092B", "\u092C", "\u092D", "\u092E") else "n")
                else:
                    out.append(signs[ch])
            elif ch == virama:
                pass
            elif ch in matras:
                out.append(matras[ch])
            elif 0x66 <= (code - base) <= 0x6F:
                out.append(str(code - base - 0x66))
            break
        if not matched:
            out.append(ch)
        i += 1

    return "".join(out)
