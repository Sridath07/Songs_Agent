"""Accurate transcription-backed subtitle pipeline, cross-check, lyrics alignment, and caching."""

from __future__ import annotations

import difflib
import html
import json
import logging
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yt_dlp

from config.constants import (
    ASSETS_FONTS_DIR,
    LYRICS_CACHE_DIR,
    REEL_HEIGHT,
    REEL_WIDTH,
    SUBTITLE_MIN_CONFIDENCE_DEFAULT,
    SUBTITLE_POS_DEFAULT,
    SUBTITLE_STYLE_DEFAULT,
)
from core.indic_text import (
    normalize_text_format,
    parse_text_format_spec,
    transliterate_indic_to_latin,
)
from core.ffmpeg_utils import (
    job_temp_dir,
    parse_timestamp,
    run_ffmpeg,
    sanitize_filename,
)
from core.subtitle_style import (
    SubtitleStyleName,
    has_indic_script,
    normalize_subtitle_style,
    render_styled_ass_file,
    resolve_subtitle_fonts,
    run_subtitle_selftest,
    split_telugu_grapheme_clusters,
    stage_subtitle_fonts,
    wrap_latin_lines as _wrap_latin_lines,
    wrap_telugu_lines,
)
from core.transcribe import (
    SubtitleComponentMissingError,
    TranscriptionResult,
    WordTiming,
    enhance_vocals_for_asr,
    extract_clip_audio_wav,
    isolate_vocals_if_enabled,
    transcribe_clip_audio,
)

logger = logging.getLogger("meherr_reel_studio.subtitles")

_TIMED_BLOCK_RE = re.compile(
    r"^\[(?P<start>[0-9:.]+)(?:\s*-\s*(?P<end>[0-9:.]+))?\]\s*(?P<rest>.*)$"
)
_VTT_TIME_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SPEAKER_TAG_RE = re.compile(r"\[[^\]]+\]")
_NORM_STRIP_RE = re.compile(r"[^\w\u0900-\u0D7F]+", re.UNICODE)


@dataclass(slots=True)
class LyricBlock:
    """One subtitle phrase block (primary line Telugu/auto + optional English translation line)."""

    index: int
    telugu: str
    english: str = ""
    start_s: float = 0.0
    end_s: float = 3.0
    words: list[WordTiming] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "telugu": self.telugu,
            "english": self.english,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "confidence": round(self.confidence, 3),
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LyricBlock:
        return cls(
            index=int(data.get("index", 0)),
            telugu=str(data.get("telugu", "")),
            english=str(data.get("english", "")),
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            words=[WordTiming.from_dict(w) for w in (data.get("words") or [])],
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass(slots=True)
class SubtitlePrepResult:
    """Complete outcome of subtitle preparation for ``run_one_tap``."""

    enabled: bool = False
    mode: str = "off"  # off | auto | lyrics | cache | skipped | instrumental | missing
    source: str = "off"  # off | whisper | whisper+caption_hint | lyrics_pasted | lyrics_cache | none
    status_line: str = "off"
    confidence: int = 0
    language: str = ""
    style: str = SUBTITLE_STYLE_DEFAULT
    subpos: str = SUBTITLE_POS_DEFAULT
    offset_s: float = 0.0
    from_cache: bool = False
    blocks: list[LyricBlock] = field(default_factory=list)
    ass_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def to_json_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "source": self.source,
            "status": self.status_line,
            "confidence": int(self.confidence),
            "language": self.language,
            "style": self.style,
            "subpos": self.subpos,
            "offset_s": round(self.offset_s, 3),
            "from_cache": self.from_cache,
            "phrases": [b.to_dict() for b in self.blocks],
        }

    def to_plain_text(self) -> str:
        lines: list[str] = []
        for b in self.blocks:
            stamp = f"[{b.start_s:05.2f} - {b.end_s:05.2f}]"
            lines.append(f"{stamp} {b.telugu}")
            if b.english:
                lines.append(f"  {b.english}")
        return "\n".join(lines).strip() + ("\n" if lines else "")


def parse_lyric_blocks(raw_text: str, default_duration_s: float = 30.0) -> list[LyricBlock]:
    """Parse blank-line-separated Telugu (+ optional English) lyric blocks."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    raw_blocks = re.split(r"\n\s*\n", normalized)
    parsed: list[LyricBlock] = []
    has_any_explicit_time = False

    for block_str in raw_blocks:
        lines = [ln.strip() for ln in block_str.splitlines() if ln.strip()]
        if not lines:
            continue

        start_s = 0.0
        end_s = 0.0
        m = _TIMED_BLOCK_RE.match(lines[0])
        if m:
            has_any_explicit_time = True
            start_s = parse_timestamp(m.group("start")) or 0.0
            end_s = parse_timestamp(m.group("end")) if m.group("end") else 0.0
            lines[0] = m.group("rest").strip()
            lines = [ln for ln in lines if ln]
            if not lines:
                continue

        telugu = lines[0]
        english = " ".join(lines[1:]) if len(lines) > 1 else ""
        parsed.append(
            LyricBlock(
                index=len(parsed),
                telugu=telugu,
                english=english,
                start_s=start_s,
                end_s=end_s,
            )
        )

    if not parsed:
        return []

    if not has_any_explicit_time:
        step = max(1.2, default_duration_s / len(parsed))
        for i, blk in enumerate(parsed):
            blk.start_s = round(i * step, 3)
            blk.end_s = round(min(default_duration_s, (i + 1) * step), 3)
    else:
        for i, blk in enumerate(parsed):
            if blk.end_s <= blk.start_s:
                nxt = parsed[i + 1].start_s if i + 1 < len(parsed) else max(blk.start_s + 2.5, default_duration_s)
                blk.end_s = round(max(blk.start_s + 1.2, nxt), 3)

    return parsed


def shift_lyric_timings(blocks: Sequence[LyricBlock], offset_s: float) -> list[LyricBlock]:
    """Shift phrase and word timings by ``offset_s`` (clamped strictly to >= 0)."""
    off = max(-3.0, min(3.0, float(offset_s)))
    shifted: list[LyricBlock] = []
    for blk in blocks:
        s = max(0.0, round(blk.start_s + off, 3))
        e = max(s + 0.4, round(blk.end_s + off, 3))
        shifted_words = [
            WordTiming(
                word=w.word,
                start_s=max(s, round(w.start_s + off, 3)),
                end_s=max(max(s, round(w.start_s + off, 3)) + 0.05, min(e, round(w.end_s + off, 3))),
                probability=w.probability,
                emphasized=w.emphasized,
            )
            for w in blk.words
        ]
        shifted.append(
            LyricBlock(
                index=blk.index,
                telugu=blk.telugu,
                english=blk.english,
                start_s=s,
                end_s=e,
                words=shifted_words,
                confidence=blk.confidence,
            )
        )
    return shifted


def _clean_caption_text(text: str) -> str:
    cleaned = _SPEAKER_TAG_RE.sub("", text or "")
    cleaned = cleaned.replace("♪", "").strip()
    return " ".join(cleaned.split())


def enforce_non_overlapping_cues(blocks: Sequence[LyricBlock], gap_s: float = 0.03) -> list[LyricBlock]:
    """Ensure consecutive subtitle cues never overlap and clamp word timings inside phrase bounds."""
    ordered = sorted(blocks, key=lambda b: (b.start_s, b.end_s))
    result: list[LyricBlock] = []
    for i, blk in enumerate(ordered):
        s = max(0.0, float(blk.start_s))
        if result and s < result[-1].end_s + gap_s:
            s = result[-1].end_s + gap_s
        e = float(blk.end_s)
        if i + 1 < len(ordered):
            nxt_s = max(0.0, float(ordered[i + 1].start_s))
            if nxt_s > s + 0.25 and e > nxt_s - gap_s:
                e = max(s + 0.35, nxt_s - gap_s)
        if e > s + 0.25:
            clamped_words: list[WordTiming] = []
            for w in blk.words:
                ws = max(s, min(e - 0.05, float(w.start_s)))
                we = max(ws + 0.04, min(e, float(w.end_s)))
                clamped_words.append(
                    WordTiming(
                        word=w.word,
                        start_s=round(ws, 3),
                        end_s=round(we, 3),
                        probability=w.probability,
                        emphasized=w.emphasized,
                    )
                )
            result.append(
                LyricBlock(
                    index=len(result),
                    telugu=blk.telugu,
                    english=blk.english,
                    start_s=round(s, 3),
                    end_s=round(e, 3),
                    words=clamped_words,
                    confidence=blk.confidence,
                )
            )
    return result


def normalize_for_match(text: str) -> str:
    """Normalize Unicode phrase for fuzzy similarity matching."""
    cleaned = _NORM_STRIP_RE.sub(" ", (text or "").lower())
    return " ".join(cleaned.split())


def _is_sentence_end(word_text: str) -> bool:
    return bool(word_text) and word_text.rstrip().endswith((".", "!", "?", ";", "।"))


def _wrap_fits_two_lines(words_chunk: list[WordTiming]) -> bool:
    text = " ".join(w.word for w in words_chunk).strip()
    if not text:
        return True
    if has_indic_script(text):
        lines = wrap_telugu_lines(text, max_chars_per_line=20, max_lines=3)
        return len(lines) <= 2 and all(len(split_telugu_grapheme_clusters(ln)) <= 22 for ln in lines)
    lines = _wrap_latin_lines(text, max_chars_per_line=28, max_lines=3)
    return len(lines) <= 2


def chunk_words_into_phrases(
    words: Sequence[WordTiming],
    clip_duration_s: float = 30.0,
    pause_threshold_s: float = 0.35,
    max_words: int = 6,
    min_display_s: float = 0.80,
    lead_in_s: float = 0.08,
    hold_s: float = 0.15,
) -> list[LyricBlock]:
    """Chunk Whisper words into readable, non-overlapping 1-2 line phrases (max 6 words)."""
    usable = [
        w
        for w in sorted(words, key=lambda item: (item.start_s, item.end_s))
        if w.word.strip() and float(w.probability) >= 0.08
    ]
    if not usable:
        return []

    raw_groups: list[list[WordTiming]] = []
    cur: list[WordTiming] = []
    for w in usable:
        if not cur:
            cur.append(w)
            continue
        prev = cur[-1]
        gap = float(w.start_s) - float(prev.end_s)
        would_exceed_words = len(cur) >= max_words
        should_split = gap > pause_threshold_s or _is_sentence_end(prev.word) or would_exceed_words
        if not should_split and not _wrap_fits_two_lines([*cur, w]):
            should_split = True

        if should_split:
            raw_groups.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        raw_groups.append(cur)

    # Filter junk / collapse identical consecutive hallucinated phrases
    deduped_groups: list[list[WordTiming]] = []
    prev_norm = ""
    for grp in raw_groups:
        mean_p = sum(w.probability for w in grp) / len(grp)
        if mean_p < 0.15 and len(raw_groups) > 1:
            continue
        norm_txt = normalize_for_match(" ".join(w.word for w in grp))
        if not norm_txt or norm_txt == prev_norm:
            continue
        prev_norm = norm_txt
        deduped_groups.append(grp)

    if not deduped_groups:
        deduped_groups = raw_groups

    blocks: list[LyricBlock] = []
    for i, grp in enumerate(deduped_groups):
        raw_start = max(0.0, float(grp[0].start_s) - lead_in_s)
        raw_end = min(clip_duration_s, float(grp[-1].end_s) + hold_s)
        # Enforce minimum display duration without bleeding into next phrase
        if (raw_end - raw_start) < min_display_s:
            nxt_limit = (
                max(raw_start + min_display_s, float(deduped_groups[i + 1][0].start_s) - 0.03)
                if i + 1 < len(deduped_groups)
                else clip_duration_s
            )
            raw_end = min(clip_duration_s, min(nxt_limit, raw_start + min_display_s))
            if (raw_end - raw_start) < min_display_s and raw_start > 0.0:
                raw_start = max(0.0, raw_end - min_display_s)

        if raw_end <= raw_start + 0.25:
            continue

        tagged_words: list[WordTiming] = []
        last_idx = len(grp) - 1
        for w_idx, w in enumerate(grp):
            w_dur = float(w.end_s) - float(w.start_s)
            is_emp = w_dur > 0.6 or (w_idx == last_idx and w_dur > 0.4)
            tagged_words.append(
                WordTiming(
                    word=w.word.strip(),
                    start_s=round(max(raw_start, float(w.start_s)), 3),
                    end_s=round(min(raw_end, max(float(w.start_s) + 0.05, float(w.end_s))), 3),
                    probability=w.probability,
                    emphasized=is_emp,
                )
            )

        phrase_text = " ".join(w.word for w in tagged_words).strip()
        mean_conf = sum(w.probability for w in tagged_words) / len(tagged_words)
        blocks.append(
            LyricBlock(
                index=len(blocks),
                telugu=phrase_text,
                english="",
                start_s=round(raw_start, 3),
                end_s=round(raw_end, 3),
                words=tagged_words,
                confidence=round(mean_conf, 3),
            )
        )

    return enforce_non_overlapping_cues(blocks, gap_s=0.03)


def _remap_text_onto_word_timings(
    new_text: str,
    orig_words: Sequence[WordTiming],
    phrase_start_s: float,
    phrase_end_s: float,
) -> list[WordTiming]:
    """Map corrected spelling tokens proportionally onto Whisper timestamps (never caption times)."""
    tokens = [t.strip() for t in new_text.split() if t.strip()]
    if not tokens:
        return list(orig_words)

    if orig_words:
        t0 = float(orig_words[0].start_s)
        t1 = float(orig_words[-1].end_s)
    else:
        t0, t1 = phrase_start_s, phrase_end_s
    span = max(0.3, t1 - t0)
    n = len(tokens)
    out: list[WordTiming] = []
    for idx, tok in enumerate(tokens):
        ws = t0 + (idx / n) * span
        we = t0 + ((idx + 1) / n) * span
        orig_match = orig_words[min(len(orig_words) - 1, int(idx * len(orig_words) / n))] if orig_words else None
        w_dur = we - ws
        emp = w_dur > 0.6 or (idx == n - 1 and w_dur > 0.4)
        out.append(
            WordTiming(
                word=tok,
                start_s=round(ws, 3),
                end_s=round(max(ws + 0.05, we), 3),
                probability=orig_match.probability if orig_match else 0.9,
                emphasized=emp,
            )
        )
    return out


def crosscheck_with_youtube_captions(
    phrases: Sequence[LyricBlock],
    caption_blocks: Sequence[LyricBlock],
    similarity_threshold: float = 0.75,
) -> tuple[list[LyricBlock], float | None]:
    """Cross-check Whisper phrases against YouTube captions (hint only, never caption timing).

    When per-line similarity >= ``similarity_threshold``, replaces Whisper text with cleaner
    caption spelling mapped onto Whisper word timings. Returns ``(phrases, overall_similarity)``.
    """
    if not phrases or not caption_blocks:
        return list(phrases), None

    clean_caps = [
        _clean_caption_text(f"{c.telugu} {c.english}".strip())
        for c in caption_blocks
        if _clean_caption_text(f"{c.telugu} {c.english}".strip())
    ]
    if not clean_caps:
        return list(phrases), None

    wh_full = normalize_for_match(" ".join(p.telugu for p in phrases))
    cap_full = normalize_for_match(" ".join(clean_caps))
    overall_sim = difflib.SequenceMatcher(None, wh_full, cap_full).ratio() if (wh_full and cap_full) else 0.0

    updated: list[LyricBlock] = []
    for blk in phrases:
        blk_norm = normalize_for_match(blk.telugu)
        best_cap = ""
        best_ratio = 0.0
        for cap_txt in clean_caps:
            cap_norm = normalize_for_match(cap_txt)
            if not cap_norm:
                continue
            r = difflib.SequenceMatcher(None, blk_norm, cap_norm).ratio()
            if r > best_ratio:
                best_ratio = r
                best_cap = cap_txt

        if best_ratio >= similarity_threshold and best_cap:
            mapped_words = _remap_text_onto_word_timings(best_cap, blk.words, blk.start_s, blk.end_s)
            updated.append(
                LyricBlock(
                    index=blk.index,
                    telugu=best_cap,
                    english=blk.english,
                    start_s=blk.start_s,
                    end_s=blk.end_s,
                    words=mapped_words,
                    confidence=max(blk.confidence, best_ratio),
                )
            )
        else:
            updated.append(blk)

    return updated, round(overall_sim, 3)


def compute_subtitle_confidence(
    transcription: TranscriptionResult,
    caption_similarity: float | None = None,
) -> int:
    """Compute 0-100 confidence combining word prob, VAD speech coverage, lang prob, and caption hint."""
    if not transcription.had_speech or not transcription.words:
        return 0

    word_prob = max(0.0, min(1.0, transcription.mean_word_prob))
    vad_score = max(0.0, min(1.0, transcription.vad_coverage / 0.35))
    lang_prob = max(0.0, min(1.0, transcription.language_probability))

    if caption_similarity is not None:
        cap_sim = max(0.0, min(1.0, float(caption_similarity)))
        score = 0.50 * word_prob + 0.20 * vad_score + 0.15 * lang_prob + 0.15 * cap_sim
    else:
        score = 0.58 * word_prob + 0.24 * vad_score + 0.18 * lang_prob

    return int(round(max(0.0, min(100.0, score * 100.0))))


def align_blocks_to_whisper_words(
    blocks: Sequence[LyricBlock],
    whisper_words: Sequence[WordTiming],
    window_start_s: float = 0.0,
    total_duration_s: float = 30.0,
) -> list[LyricBlock]:
    """Fuzzy-match user lyric blocks to Whisper words and interpolate unmatched blocks smoothly."""
    if not blocks:
        return []

    rel_words = [
        WordTiming(
            w.word,
            max(0.0, float(w.start_s) - window_start_s),
            max(0.1, float(w.end_s) - window_start_s),
            probability=w.probability,
        )
        for w in (whisper_words or [])
        if float(w.end_s) >= window_start_s and (float(w.start_s) - window_start_s) <= total_duration_s
    ]

    if not rel_words:
        out: list[LyricBlock] = []
        for blk in blocks:
            w_list = _remap_text_onto_word_timings(blk.telugu, [], blk.start_s, blk.end_s)
            out.append(
                LyricBlock(
                    index=blk.index,
                    telugu=blk.telugu,
                    english=blk.english,
                    start_s=round(blk.start_s, 3),
                    end_s=round(min(total_duration_s, blk.end_s), 3),
                    words=w_list,
                    confidence=1.0,
                )
            )
        return enforce_non_overlapping_cues(out, gap_s=0.03)

    n_words = len(rel_words)
    n_blocks = len(blocks)
    anchors: list[tuple[float, float] | None] = []
    cursor = 0

    for blk in blocks:
        target_phrase = normalize_for_match(blk.telugu or blk.english)
        target_tokens = target_phrase.split()
        expected_span = max(1, min(max(1, n_words - cursor), max(len(target_tokens), n_words // max(1, n_blocks))))

        best_pos = cursor
        best_sim = -1.0
        search_hi = min(n_words - 1, cursor + max(6, expected_span * 2))
        for pos in range(cursor, search_hi + 1):
            cand_slice = normalize_for_match(" ".join(w.word for w in rel_words[pos : pos + expected_span]))
            sim = difflib.SequenceMatcher(None, target_phrase, cand_slice).ratio()
            if sim > best_sim:
                best_sim = sim
                best_pos = pos

        if best_sim >= 0.28 and best_pos < n_words:
            start_t = max(0.0, rel_words[best_pos].start_s - 0.08)
            end_idx = min(n_words - 1, best_pos + expected_span - 1)
            end_t = min(total_duration_s, max(start_t + 0.80, rel_words[end_idx].end_s + 0.15))
            anchors.append((start_t, end_t))
            cursor = min(n_words - 1, end_idx + 1)
        else:
            anchors.append(None)

    # Interpolate any unmatched blocks evenly between matched neighbors (or speech bounds)
    speech_start = max(0.0, rel_words[0].start_s - 0.08)
    speech_end = min(total_duration_s, max(speech_start + 1.0, rel_words[-1].end_s + 0.15))

    resolved_times: list[tuple[float, float]] = [(0.0, 1.0)] * n_blocks
    i = 0
    while i < n_blocks:
        if anchors[i] is not None:
            resolved_times[i] = anchors[i]  # type: ignore[assignment]
            i += 1
            continue
        run_start = i
        while i < n_blocks and anchors[i] is None:
            i += 1
        run_end = i  # exclusive
        t_left = resolved_times[run_start - 1][1] + 0.04 if run_start > 0 else speech_start
        t_right = anchors[run_end][0] - 0.04 if run_end < n_blocks and anchors[run_end] is not None else speech_end
        if t_right <= t_left + 0.5:
            t_right = min(total_duration_s, t_left + max(1.0, (run_end - run_start) * 1.2))
        count = run_end - run_start
        step = max(0.8, (t_right - t_left) / count)
        for offset_i, idx_b in enumerate(range(run_start, run_end)):
            bs = t_left + offset_i * step
            be = min(total_duration_s, max(bs + 0.80, t_left + (offset_i + 1) * step - 0.03))
            resolved_times[idx_b] = (bs, be)

    aligned: list[LyricBlock] = []
    for blk, (st, en) in zip(blocks, resolved_times):
        en_clamped = min(total_duration_s, max(st + 0.80, en))
        word_list = _remap_text_onto_word_timings(blk.telugu, [], st, en_clamped)
        aligned.append(
            LyricBlock(
                index=blk.index,
                telugu=blk.telugu,
                english=blk.english,
                start_s=round(st, 3),
                end_s=round(en_clamped, 3),
                words=word_list,
                confidence=1.0,
            )
        )
    return enforce_non_overlapping_cues(aligned, gap_s=0.03)


def force_align_lyrics(
    blocks: Sequence[LyricBlock],
    wav_path: Path | None,
    transcription: TranscriptionResult | None,
    clip_offset_s: float = 0.0,
    clip_duration_s: float = 30.0,
    language: str | None = None,
) -> list[LyricBlock]:
    """Align user-provided lyric blocks to clip audio without altering lyric text."""
    if not blocks:
        return []

    # Optional stable-ts exact forced alignment if installed
    if wav_path is not None and wav_path.is_file():
        try:
            import stable_whisper  # type: ignore[import-not-found]

            text_for_align = "\n".join(b.telugu for b in blocks if b.telugu.strip())
            if text_for_align.strip():
                model = stable_whisper.load_faster_whisper("medium")
                try:
                    aligned_res = model.align(str(wav_path), text_for_align, language=language or "te")
                    seg_list = list(getattr(aligned_res, "segments", []) or [])
                    if len(seg_list) >= len(blocks):
                        out: list[LyricBlock] = []
                        for blk, seg in zip(blocks, seg_list):
                            st = max(0.0, float(getattr(seg, "start", blk.start_s)) - clip_offset_s - 0.08)
                            en = min(
                                clip_duration_s,
                                max(st + 0.80, float(getattr(seg, "end", st + 2.0)) - clip_offset_s + 0.15),
                            )
                            seg_words = [
                                WordTiming(
                                    word=str(getattr(w, "word", "")).strip(),
                                    start_s=max(st, float(getattr(w, "start", st)) - clip_offset_s),
                                    end_s=min(en, float(getattr(w, "end", en)) - clip_offset_s),
                                    probability=1.0,
                                )
                                for w in (getattr(seg, "words", None) or [])
                                if str(getattr(w, "word", "")).strip()
                            ] or _remap_text_onto_word_timings(blk.telugu, [], st, en)
                            out.append(
                                LyricBlock(
                                    index=blk.index,
                                    telugu=blk.telugu,
                                    english=blk.english,
                                    start_s=round(st, 3),
                                    end_s=round(en, 3),
                                    words=seg_words,
                                    confidence=1.0,
                                )
                            )
                        return enforce_non_overlapping_cues(out, gap_s=0.03)
                finally:
                    del model
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("stable-ts alignment skipped (%s); using difflib alignment.", exc)

    wh_words = transcription.words if transcription is not None else []
    return align_blocks_to_whisper_words(blocks, wh_words, window_start_s=0.0, total_duration_s=clip_duration_s)


def lyrics_cache_path(song: str, cache_dir: Path | None = None) -> Path:
    """Return deterministic cache path ``lyrics_cache/<sanitized_song>.json``."""
    safe = sanitize_filename(song or "song", max_length=80)
    return (cache_dir or LYRICS_CACHE_DIR) / f"{safe}.json"


def save_lyrics_cache(
    song: str,
    clip_start_s: float,
    clip_duration_s: float,
    blocks: Sequence[LyricBlock],
    cache_dir: Path | None = None,
) -> Path | None:
    """Persist aligned lyric blocks (words + song-relative timestamps) per song."""
    if not song.strip() or not blocks:
        return None
    path = lyrics_cache_path(song, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "song": song,
        "clip_start_s": round(clip_start_s, 3),
        "clip_duration_s": round(clip_duration_s, 3),
        "blocks": [
            {
                "telugu": b.telugu,
                "english": b.english,
                "abs_start_s": round(clip_start_s + b.start_s, 3),
                "abs_end_s": round(clip_start_s + b.end_s, 3),
                "words": [
                    {
                        "word": w.word,
                        "abs_start_s": round(clip_start_s + w.start_s, 3),
                        "abs_end_s": round(clip_start_s + w.end_s, 3),
                        "emphasized": w.emphasized,
                    }
                    for w in b.words
                ],
            }
            for b in blocks
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_lyrics_cache(
    song: str,
    clip_start_s: float,
    clip_duration_s: float,
    cache_dir: Path | None = None,
) -> tuple[list[LyricBlock] | None, bool]:
    """Load cached lyrics for ``song``.

    Returns ``(blocks, timings_cover_window)``:
      - If cached timestamps overlap the requested window, returns blocks shifted to clip start with ``True``.
      - Otherwise returns the cached text blocks cleanly with ``False`` so they can be re-aligned to the new audio window.
    """
    if not song.strip():
        return None, False
    path = lyrics_cache_path(song, cache_dir=cache_dir)
    if not path.is_file():
        return None, False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False

    raw_blocks = raw.get("blocks") or []
    if not raw_blocks:
        return None, False

    win_end = clip_start_s + clip_duration_s
    overlapping: list[LyricBlock] = []
    text_only: list[LyricBlock] = []

    for idx, rb in enumerate(raw_blocks):
        te = str(rb.get("telugu", "")).strip()
        en = str(rb.get("english", "")).strip()
        if not te and not en:
            continue
        abs_s = float(rb.get("abs_start_s", 0.0))
        abs_e = float(rb.get("abs_end_s", abs_s + 2.0))
        text_only.append(LyricBlock(index=len(text_only), telugu=te, english=en, start_s=0.0, end_s=2.0))

        if abs_e > clip_start_s + 0.1 and abs_s < win_end - 0.1:
            rs = max(0.0, abs_s - clip_start_s)
            re_ = min(clip_duration_s, abs_e - clip_start_s)
            if re_ - rs >= 0.4:
                words_rel = [
                    WordTiming(
                        word=str(w.get("word", "")),
                        start_s=max(rs, float(w.get("abs_start_s", abs_s)) - clip_start_s),
                        end_s=min(re_, max(rs + 0.05, float(w.get("abs_end_s", abs_e)) - clip_start_s)),
                        emphasized=bool(w.get("emphasized", False)),
                    )
                    for w in (rb.get("words") or [])
                    if str(w.get("word", "")).strip()
                ]
                overlapping.append(
                    LyricBlock(
                        index=len(overlapping),
                        telugu=te,
                        english=en,
                        start_s=round(rs, 3),
                        end_s=round(re_, 3),
                        words=words_rel,
                    )
                )

    cached_start = float(raw.get("clip_start_s", -999.0))
    if overlapping and abs(cached_start - clip_start_s) <= 2.0:
        return enforce_non_overlapping_cues(overlapping, gap_s=0.03), True
    return text_only or None, False


def _normalize_caption_line(raw: str) -> str:
    cleaned = html.unescape(_HTML_TAG_RE.sub("", raw or ""))
    return " ".join(cleaned.replace("\r", " ").replace("\n", " ").split()).strip()


def parse_json3_captions(json3_text: str) -> list[LyricBlock]:
    """Parse YouTube ``json3`` captions into ``LyricBlock`` items (hint text)."""
    try:
        data = json.loads(json3_text or "{}")
    except json.JSONDecodeError:
        return []

    events = data.get("events") or []
    raw_cues: list[tuple[float, float, str]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        if not isinstance(segs, list) or not segs:
            continue
        joined = "".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict))
        text = _normalize_caption_line(joined)
        if not text:
            continue
        t_start_ms = float(ev.get("tStartMs", 0.0) or 0.0)
        d_dur_ms = float(ev.get("dDurationMs", 2500.0) or 2500.0)
        s_sec = max(0.0, t_start_ms / 1000.0)
        e_sec = max(s_sec + 0.4, (t_start_ms + d_dur_ms) / 1000.0)
        if raw_cues and raw_cues[-1][2].lower() == text.lower() and abs(s_sec - raw_cues[-1][0]) < 0.8:
            prev_s, prev_e, prev_t = raw_cues[-1]
            raw_cues[-1] = (prev_s, max(prev_e, e_sec), prev_t)
            continue
        raw_cues.append((s_sec, e_sec, text))

    return [
        LyricBlock(index=idx, telugu=text, english="", start_s=round(s_sec, 3), end_s=round(e_sec, 3))
        for idx, (s_sec, e_sec, text) in enumerate(raw_cues)
    ]


def parse_vtt_captions(vtt_text: str) -> list[LyricBlock]:
    """Parse WebVTT/SRT captions into ``LyricBlock`` items, deduplicating rolling lines."""
    blocks: list[LyricBlock] = []
    lines = vtt_text.replace("\r\n", "\n").splitlines()
    i = 0
    while i < len(lines):
        m = _VTT_TIME_RE.search(lines[i])
        if m:
            s = parse_timestamp(m.group("start").replace(",", ".")) or 0.0
            e = parse_timestamp(m.group("end").replace(",", ".")) or (s + 2.0)
            i += 1
            text_lines: list[str] = []
            while i < len(lines) and lines[i].strip():
                cleaned = _normalize_caption_line(lines[i])
                if cleaned and cleaned not in text_lines:
                    text_lines.append(cleaned)
                i += 1
            if blocks and len(text_lines) >= 2 and text_lines[0] == blocks[-1].telugu:
                text_lines = text_lines[1:]
            if text_lines:
                first = text_lines[0]
                if blocks and blocks[-1].telugu.lower() == first.lower() and (s - blocks[-1].start_s) < 0.8 and len(text_lines) == 1:
                    blocks[-1].end_s = round(max(blocks[-1].end_s, e), 3)
                else:
                    blocks.append(
                        LyricBlock(
                            index=len(blocks),
                            telugu=first,
                            english=" ".join(text_lines[1:]) if len(text_lines) > 1 else "",
                            start_s=round(s, 3),
                            end_s=round(max(s + 0.5, e), 3),
                        )
                    )
        i += 1
    return blocks


def slice_captions_for_window(
    blocks: Sequence[LyricBlock],
    window_start_s: float,
    window_end_s: float,
) -> list[LyricBlock]:
    """Slice captions to ``[0, window_end - window_start]`` for hint cross-checking."""
    win_dur = max(0.5, window_end_s - window_start_s)
    sliced: list[LyricBlock] = []
    for blk in blocks:
        if blk.end_s <= window_start_s + 0.15 or blk.start_s >= window_end_s - 0.15:
            continue
        rel_s = max(0.0, blk.start_s - window_start_s)
        rel_e = min(win_dur, blk.end_s - window_start_s)
        if rel_e - rel_s < 0.35:
            continue
        te_clean = _clean_caption_text(blk.telugu)
        en_clean = _clean_caption_text(blk.english)
        if not te_clean and not en_clean:
            continue
        if not te_clean and en_clean:
            te_clean, en_clean = en_clean, ""
        elif te_clean and en_clean and not has_indic_script(te_clean) and not has_indic_script(en_clean):
            te_clean = f"{te_clean} {en_clean}".strip()
            en_clean = ""
        sliced.append(
            LyricBlock(
                index=len(sliced),
                telugu=te_clean,
                english=en_clean,
                start_s=round(rel_s, 3),
                end_s=round(rel_e, 3),
            )
        )
    return enforce_non_overlapping_cues(sliced)


def _pick_preferred_language(keys: Sequence[str], original_language: str = "") -> str | None:
    usable = [k for k in keys if k and k.lower() != "live_chat"]
    if not usable:
        return None

    def _match_lang(target: str) -> str | None:
        t = target.strip().lower()
        if not t:
            return None
        base = re.split(r"[-_]", t)[0]
        for k in usable:
            if k.lower() == t:
                return k
        for k in usable:
            k_low = k.lower()
            if k_low == base or k_low.startswith(f"{base}-") or k_low.startswith(f"{base}_"):
                return k
        return None

    if original_language:
        matched = _match_lang(original_language)
        if matched is not None:
            return matched

    for en_cand in ("en", "en-US", "en-GB", "en-IN", "en-orig"):
        matched = _match_lang(en_cand)
        if matched is not None:
            return matched

    return usable[0]


def select_caption_track(
    subtitles: dict[str, Any] | None,
    automatic_captions: dict[str, Any] | None,
    original_language: str = "",
) -> tuple[str | None, str]:
    """Select best caption track (manual preferred over auto, matching original language)."""
    manual_keys = [k for k in (subtitles or {}).keys() if k.lower() != "live_chat"]
    if manual_keys:
        lang = _pick_preferred_language(manual_keys, original_language)
        if lang is not None:
            return lang, "manual"

    auto_keys = [k for k in (automatic_captions or {}).keys() if k.lower() != "live_chat"]
    if auto_keys:
        lang = _pick_preferred_language(auto_keys, original_language)
        if lang is not None:
            return lang, "auto"

    return None, ""


def download_best_caption_file(
    url: str,
    dest_dir: Path,
    subtitles: dict[str, Any] | None,
    automatic_captions: dict[str, Any] | None,
    original_language: str = "",
    cancel_event: threading.Event | None = None,
) -> tuple[Path | None, str, str]:
    """Download ONLY the caption file (json3/vtt/srt) as a spelling hint via yt-dlp."""
    lang, source_kind = select_caption_track(subtitles, automatic_captions, original_language)
    if not lang or not source_kind:
        return None, "", ""
    if cancel_event is not None and cancel_event.is_set():
        return None, source_kind, lang

    dest_dir.mkdir(parents=True, exist_ok=True)
    for leftover in dest_dir.glob("yt_cap*"):
        leftover.unlink(missing_ok=True)

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ignoreerrors": True,
        "cachedir": False,
        "skip_download": True,
        "writesubtitles": source_kind == "manual",
        "writeautomaticsub": source_kind == "auto",
        "subtitleslangs": [lang],
        "subtitlesformat": "json3/vtt/srt/best",
        "outtmpl": str(dest_dir / "yt_cap.%(ext)s"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        logger.warning("Caption hint download failed (%s)", exc)
        return None, source_kind, lang

    for ext in ("json3", "vtt", "srt"):
        matches = sorted(dest_dir.glob(f"yt_cap*.{ext}"))
        if matches:
            return matches[0], source_kind, lang
    return None, source_kind, lang


def fetch_and_slice_youtube_captions(
    url: str,
    subtitles: dict[str, Any] | None,
    automatic_captions: dict[str, Any] | None,
    original_language: str,
    window_start_s: float,
    window_end_s: float,
    dest_dir: Path,
    cancel_event: threading.Event | None = None,
) -> tuple[list[LyricBlock], str, str, str]:
    """Download and slice YouTube caption text for cross-checking / initial_prompt hints."""
    cap_path, source_kind, lang = download_best_caption_file(
        url=url,
        dest_dir=dest_dir,
        subtitles=subtitles,
        automatic_captions=automatic_captions,
        original_language=original_language,
        cancel_event=cancel_event,
    )
    if cap_path is None:
        return [], source_kind or "none", lang, "no captions"

    raw_text = cap_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_json3_captions(raw_text) if cap_path.suffix.lower() == ".json3" else parse_vtt_captions(raw_text)
    sliced = slice_captions_for_window(parsed, window_start_s, window_end_s)
    return sliced, source_kind, lang, ("ok" if sliced else "empty")


def import_youtube_captions(
    url: str,
    preferred_langs: Sequence[str] = ("te", "en-IN", "en", "ta", "hi"),
) -> list[LyricBlock]:
    """Download caption hint blocks for inspection in Streamlit."""
    with job_temp_dir("yt_subs") as job_dir:
        probe_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True, "cachedir": False}
        manual: dict[str, Any] = {}
        auto: dict[str, Any] = {}
        orig_lang = ""
        try:
            with yt_dlp.YoutubeDL(probe_opts) as ydl:
                info = ydl.extract_info(url, download=False) or {}
                manual = info.get("subtitles") or {}
                auto = info.get("automatic_captions") or {}
                orig_lang = str(info.get("language") or "")
        except Exception as exc:
            logger.warning("Subtitle hint inspection failed: %s", exc)

        cap_path, _, _ = download_best_caption_file(
            url=url,
            dest_dir=job_dir,
            subtitles=manual,
            automatic_captions=auto,
            original_language=orig_lang or (preferred_langs[0] if preferred_langs else ""),
        )
        if cap_path is None:
            return []
        raw = cap_path.read_text(encoding="utf-8", errors="replace")
        return parse_json3_captions(raw) if cap_path.suffix.lower() == ".json3" else parse_vtt_captions(raw)


def generate_ass_file(
    blocks: Sequence[LyricBlock],
    dest_path: Path,
    style: SubtitleStyleName = "gold",
    subpos: str = SUBTITLE_POS_DEFAULT,
    song_title: str = "",
    notitle: bool = False,
    beat_pulse: bool = False,
    beat_times_s: Sequence[float] | None = None,
    backdrop: str = "blur",
    y_center: int | None = None,
    telugu_font_family: str | None = None,
    english_font_family: str | None = None,
    english_italic_family: str | None = None,
    telugu_font_size: int | None = None,
    english_font_size: int | None = None,
    format_mode: str = "reel",
) -> Path:
    """Delegate ASS generation to ``core.subtitle_style.render_styled_ass_file``."""
    _ = (telugu_font_size, english_font_size)
    clean_blocks = enforce_non_overlapping_cues(blocks, gap_s=0.03)
    return render_styled_ass_file(
        clean_blocks,
        dest_path,
        style=style,
        subpos=subpos,
        song_title=song_title,
        notitle=notitle,
        beat_pulse=beat_pulse,
        beat_times_s=beat_times_s,
        backdrop=backdrop,
        y_center=y_center,
        telugu_font_family=telugu_font_family,
        latin_font_family=english_font_family,
        english_italic_family=english_italic_family,
        assets_fonts_dir=ASSETS_FONTS_DIR,
        format_mode=format_mode,
    )


def check_telugu_ass_shaping() -> tuple[bool, str]:
    """Run startup Telugu + English HarfBuzz ASS shaping self-test."""
    return run_subtitle_selftest()


def transcribe_words_faster_whisper(
    audio_path: Path,
    model_size: str = "medium",
) -> list[WordTiming]:
    """Convenience wrapper returning Whisper word timings for ``cli.py`` / ``app.py``."""
    _ = model_size
    res = transcribe_clip_audio(audio_path)
    return res.words


def render_subtitle_sync_preview(
    base_video_path: Path,
    blocks: Sequence[LyricBlock],
    output_mp4: Path,
    sync_offset_s: float = 0.0,
    style: str = "gold",
    subpos: str = SUBTITLE_POS_DEFAULT,
    song_title: str = "",
    notitle: bool = False,
    y_center: int | None = None,
) -> Path:
    """Render a quick 540x960 preview (up to 3s+ clip) for style / offset inspection."""
    shifted = shift_lyric_timings(blocks, sync_offset_s)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with job_temp_dir("sub_preview") as job_dir:
        te_family, en_family, en_it_family = stage_subtitle_fonts(job_dir, ASSETS_FONTS_DIR)
        generate_ass_file(
            shifted,
            job_dir / "preview.ass",
            style=style,  # type: ignore[arg-type]
            subpos=subpos,
            song_title=song_title,
            notitle=notitle,
            y_center=y_center,
            telugu_font_family=te_family,
            english_font_family=en_family,
            english_italic_family=en_it_family,
        )
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(base_video_path.resolve()),
            "-vf",
            f"scale={REEL_WIDTH}:{REEL_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={REEL_WIDTH}:{REEL_HEIGHT}:(ow-iw)/2:(oh-ih)/2:#08080a,"
            f"ass=filename=preview.ass:fontsdir=fonts,scale=540:960:flags=fast_bilinear,format=yuv420p",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "sub_prev.mp4",
        ]
        run_ffmpeg(cmd, cwd=job_dir)
        shutil.copy2(job_dir / "sub_prev.mp4", output_mp4)
    return output_mp4


def render_style_preview_clip(
    phrase: LyricBlock | None = None,
    style: str = "gold",
    subpos: str = "below",
    song_title: str = "Sample Song - Artist",
    dest_mp4: Path | None = None,
) -> Path:
    """Render a 3-second dark preview clip of a single phrase in the chosen style for Streamlit."""
    out_path = dest_mp4 or (job_temp_dir("ui_prev").__enter__() / f"style_{style}.mp4")
    cue = phrase or LyricBlock(0, "నువ్వంటే నాకు ప్రాణం", "You are my very breath", 0.3, 2.7)
    # Build sample word timings so karaoke/pop/neon animate vividly across the 3s preview
    cue.words = _remap_text_onto_word_timings(cue.telugu, [], cue.start_s, cue.end_s)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with job_temp_dir("style_prev") as job_dir:
        te_fam, en_fam, en_it_fam = stage_subtitle_fonts(job_dir, ASSETS_FONTS_DIR)
        generate_ass_file(
            [cue],
            job_dir / "style_prev.ass",
            style=style,  # type: ignore[arg-type]
            subpos=subpos,
            song_title=song_title,
            notitle=False,
            telugu_font_family=te_fam,
            english_font_family=en_fam,
            english_italic_family=en_it_fam,
        )
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=#0d0e14:s={REEL_WIDTH}x{REEL_HEIGHT}:r=30:d=3.0",
            "-vf",
            "ass=filename=style_prev.ass:fontsdir=fonts,scale=540:960:flags=fast_bilinear,format=yuv420p",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "preview.mp4",
        ]
        run_ffmpeg(cmd, cwd=job_dir)
        shutil.copy2(job_dir / "preview.mp4", out_path)
    return out_path


_LRC_LINE_RE = re.compile(r"^\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]\s*(.*)$")


def _parse_lrc_lyrics(lrc_text: str) -> list[LyricBlock]:
    """Parse ``[mm:ss.xx] line`` LRC text into timed ``LyricBlock`` items."""
    raw_entries: list[tuple[float, str]] = []
    for ln in (lrc_text or "").splitlines():
        m = _LRC_LINE_RE.match(ln.strip())
        if not m:
            continue
        t_s = int(m.group(1)) * 60.0 + float(m.group(2))
        txt = m.group(3).strip()
        if txt:
            raw_entries.append((t_s, txt))
    if not raw_entries:
        return []
    raw_entries.sort(key=lambda x: x[0])
    blocks: list[LyricBlock] = []
    for idx, (st, txt) in enumerate(raw_entries):
        nxt_st = raw_entries[idx + 1][0] if idx + 1 < len(raw_entries) else st + 4.0
        en = max(st + 0.8, min(st + 6.0, nxt_st - 0.05))
        blocks.append(LyricBlock(index=idx, telugu=txt, start_s=round(st, 3), end_s=round(en, 3), confidence=0.95))
    return blocks


def _build_lyrics_queries(song: str) -> list[str]:
    """Generate ordered search queries from a YouTube/cleaned song title."""
    raw = str(song or "").strip()
    if not raw:
        return []
    seen: set[str] = set()
    queries: list[str] = []

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", q).strip(" -|–—")
        if len(cleaned) >= 3 and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            queries.append(cleaned)

    _add(raw)
    stripped = re.sub(r"[\(\[][^\)\]]*[\)\]]", " ", raw)
    stripped = re.sub(
        r"\b(official|video\s+song|full\s+video|full\s+song|lyrical|lyric\s+video|lyric|audio|4k|hd|uhd|1080p|jukebox)\b",
        " ",
        stripped,
        flags=re.IGNORECASE,
    )
    _add(stripped)
    for part in re.split(r"\s*[-–—|]\s*", stripped):
        low = part.lower()
        if any(skip in low for skip in ("songs", "full video", "official", "audio", "lyrical")):
            continue
        _add(part)
    return queries


def fetch_online_lyrics(
    song: str,
    clip_start_s: float,
    clip_duration_s: float,
    text_format: str = "auto",
    source_duration_s: float = 0.0,
) -> tuple[list[LyricBlock], str]:
    """Fetch real human-written lyrics from LRCLIB (``synced`` LRC or ``plain``).

    Returns ``(blocks, kind)`` where ``kind`` is ``"synced"``, ``"plain"``, or ``""``.
    For ``"synced"``, ``blocks`` are already sliced & shifted to ``[0, clip_duration_s]``.
    """
    queries = _build_lyrics_queries(song)
    if not queries:
        return [], ""

    try:
        import httpx
    except ImportError:
        return [], ""

    fmt_key = normalize_text_format(text_format)
    forced_lang, do_translit = parse_text_format_spec(fmt_key)
    from core.indic_text import detect_indic_script, has_any_indic_script

    candidates: list[dict[str, Any]] = []
    for q in queries:
        try:
            resp = httpx.get("https://lrclib.net/api/search", params={"q": q}, timeout=6.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data:
                    valid = [
                        d for d in data
                        if isinstance(d, dict) and (d.get("syncedLyrics") or d.get("plainLyrics"))
                    ]
                    if valid:
                        candidates.extend(valid)
                        # Stop early if we already found synced lyrics
                        if any(d.get("syncedLyrics") for d in valid):
                            break
        except Exception as exc:
            logger.debug("LRCLIB lookup failed for %r (%s)", q, exc)

    if not candidates:
        return [], ""

    def _score(item: dict[str, Any]) -> tuple[int, int]:
        synced = str(item.get("syncedLyrics") or "").strip()
        plain = str(item.get("plainLyrics") or "").strip()
        sample = synced or plain
        if not sample:
            return (-1, 0)
        sc = 12 if synced else 4
        script = detect_indic_script(sample)
        if forced_lang in ("te", "hi", "ta", "ml"):
            if script == forced_lang:
                sc += 20
            elif not has_any_indic_script(sample) and do_translit:
                sc += 12
        elif forced_lang == "en" and not has_any_indic_script(sample):
            sc += 10
        if source_duration_s > 0 and item.get("duration"):
            diff = abs(float(item["duration"]) - float(source_duration_s))
            if diff <= 5.0:
                sc += 8
            elif diff <= 15.0:
                sc += 4
        return (sc, len(sample))

    best = max(candidates, key=_score)
    synced_txt = str(best.get("syncedLyrics") or "").strip()
    plain_txt = str(best.get("plainLyrics") or "").strip()

    if synced_txt:
        parsed = _parse_lrc_lyrics(synced_txt)
        win_end = clip_start_s + clip_duration_s
        sliced = [
            LyricBlock(
                index=idx,
                telugu=b.telugu,
                start_s=round(max(0.0, b.start_s - clip_start_s), 3),
                end_s=round(min(clip_duration_s, max(0.3, b.end_s - clip_start_s)), 3),
                confidence=0.95,
            )
            for idx, b in enumerate(parsed)
            if b.end_s > clip_start_s and b.start_s < win_end
        ]
        if sliced:
            return sliced, "synced"

    if plain_txt:
        plain_blocks = parse_lyric_blocks(plain_txt, default_duration_s=clip_duration_s)
        if plain_blocks:
            return plain_blocks, "plain"

    return [], ""


def prepare_clip_subtitles(
    *,
    job_dir: Path,
    source_media: Path,
    url: str,
    song: str,
    clip_start_s: float,
    clip_duration_s: float,
    source_trim_offset_s: float,
    style: str = SUBTITLE_STYLE_DEFAULT,
    subpos: str = SUBTITLE_POS_DEFAULT,
    offset_s: float = 0.0,
    force_subs: bool = False,
    min_confidence: int = SUBTITLE_MIN_CONFIDENCE_DEFAULT,
    isolate_vocals: bool = False,
    lyrics_text: str = "",
    beat_pulse: bool = False,
    beat_times_s: Sequence[float] | None = None,
    notitle: bool = False,
    backdrop: str = "blur",
    metadata_language: str = "",
    subtitles_dict: dict[str, Any] | None = None,
    automatic_captions_dict: dict[str, Any] | None = None,
    cache_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    format_mode: str = "reel",
    text_format: str = "auto",
    source_duration_s: float = 0.0,
) -> SubtitlePrepResult:
    """Run the full subtitle pipeline: extract audio -> Whisper/alignment -> cross-check -> ASS.

    YouTube captions are NEVER used directly as the subtitle text; they are fetched only
    as a spelling hint for initial_prompt and >=0.75 similarity cross-checking.
    """
    style_key = normalize_subtitle_style(style)
    raw_pos = str(subpos or SUBTITLE_POS_DEFAULT).lower().strip()
    pos_key = raw_pos if raw_pos in ("over", "float") else "below"
    off_clamped = max(-3.0, min(3.0, float(offset_s)))
    fmt_key = normalize_text_format(text_format)
    forced_lang, do_translit = parse_text_format_spec(fmt_key)

    def _maybe_translit_blocks(blks: list[LyricBlock]) -> list[LyricBlock]:
        if not do_translit:
            return blks
        out: list[LyricBlock] = []
        for b in blks:
            new_words = [
                WordTiming(
                    word=transliterate_indic_to_latin(w.word),
                    start_s=w.start_s,
                    end_s=w.end_s,
                    probability=w.probability,
                    emphasized=w.emphasized,
                )
                for w in (b.words or [])
            ]
            out.append(
                LyricBlock(
                    index=b.index,
                    telugu=transliterate_indic_to_latin(b.telugu),
                    english=b.english,
                    start_s=b.start_s,
                    end_s=b.end_s,
                    words=new_words,
                    confidence=b.confidence,
                )
            )
        return out

    pasted_blocks = parse_lyric_blocks(lyrics_text, default_duration_s=clip_duration_s) if lyrics_text.strip() else []
    cached_blocks: list[LyricBlock] | None = None
    cached_timings_ready = False
    from_cache = False

    if not pasted_blocks:
        cached_blocks, cached_timings_ready = load_lyrics_cache(
            song,
            clip_start_s=clip_start_s,
            clip_duration_s=clip_duration_s,
            cache_dir=cache_dir,
        )
        if cached_blocks:
            from_cache = True

    active_lyrics = pasted_blocks or cached_blocks
    lyrics_mode = bool(active_lyrics)

    # Fetch real online lyrics (LRCLIB synced/plain) before falling back to raw Whisper
    if not lyrics_mode and song.strip():
        try:
            online_blocks, online_kind = fetch_online_lyrics(
                song,
                clip_start_s=clip_start_s,
                clip_duration_s=clip_duration_s,
                text_format=fmt_key,
                source_duration_s=source_duration_s,
            )
            if online_kind == "synced" and online_blocks:
                final_online = shift_lyric_timings(online_blocks, off_clamped) if abs(off_clamped) > 1e-6 else online_blocks
                final_online = _maybe_translit_blocks(final_online)
                ass_dest = job_dir / "subtitles.ass"
                generate_ass_file(
                    final_online,
                    ass_dest,
                    style=style_key,  # type: ignore[arg-type]
                    subpos=pos_key,
                    song_title=song,
                    notitle=notitle,
                    beat_pulse=beat_pulse,
                    beat_times_s=beat_times_s,
                    backdrop=backdrop,
                    format_mode=format_mode,
                )
                return SubtitlePrepResult(
                    enabled=True,
                    mode="auto",
                    source="lrclib_synced",
                    status_line=f"on (synced lyrics, style {style_key})",
                    confidence=95,
                    language=forced_lang or metadata_language or "",
                    style=style_key,
                    subpos=pos_key,
                    offset_s=off_clamped,
                    blocks=final_online,
                    ass_path=ass_dest,
                )
            if online_kind == "plain" and online_blocks:
                active_lyrics = online_blocks
                lyrics_mode = True
        except Exception as exc:
            logger.debug("Online lyrics lookup skipped (%s)", exc)

    # Fast path when cached lyrics already match this exact window & timings
    if cached_blocks and cached_timings_ready:
        final_blocks = shift_lyric_timings(cached_blocks, off_clamped) if abs(off_clamped) > 1e-6 else list(cached_blocks)
        ass_dest = job_dir / "subtitles.ass"
        generate_ass_file(
            final_blocks,
            ass_dest,
            style=style_key,  # type: ignore[arg-type]
            subpos=pos_key,
            song_title=song,
            notitle=notitle,
            beat_pulse=beat_pulse,
            beat_times_s=beat_times_s,
            backdrop=backdrop,
            format_mode=format_mode,
        )
        return SubtitlePrepResult(
            enabled=True,
            mode="cache",
            source="lyrics_cache",
            status_line=f"on (your lyrics, aligned to the audio, style {style_key} (lyrics from your earlier upload))",
            confidence=100,
            language=metadata_language or "",
            style=style_key,
            subpos=pos_key,
            offset_s=off_clamped,
            from_cache=True,
            blocks=final_blocks,
            ass_path=ass_dest,
        )

    # Fetch YouTube caption track ONLY as spelling hint / cross-check (never directly used)
    hint_blocks: list[LyricBlock] = []
    hint_lang = ""
    if url and not lyrics_mode:
        try:
            hint_blocks, _src_k, hint_lang, _cap_st = fetch_and_slice_youtube_captions(
                url=url,
                subtitles=subtitles_dict,
                automatic_captions=automatic_captions_dict,
                original_language=metadata_language,
                window_start_s=clip_start_s,
                window_end_s=clip_start_s + clip_duration_s,
                dest_dir=job_dir,
                cancel_event=cancel_event,
            )
        except Exception as exc:
            logger.debug("YouTube caption hint unavailable (%s)", exc)

    hint_lang_clean = (metadata_language or hint_lang or "").strip()
    lang_code = hint_lang_clean.split("-")[0].split("_")[0].lower()
    # Respect explicit text_format language first; otherwise never lock Whisper to 'en' from YT metadata alone
    whisper_lang = forced_lang or (hint_lang_clean if lang_code in ("te", "hi", "ta", "ml") else "")
    hint_sample = " ".join(b.telugu for b in hint_blocks[:3]).strip()[:220]
    prompt_parts = [p for p in (song.strip(), hint_sample) if p]
    initial_prompt = " — ".join(prompt_parts)

    # Extract clip audio (+1s padding) for Whisper / alignment
    raw_wav = job_dir / "sub_audio_16k.wav"
    wav_path, lead_pad_s = extract_clip_audio_wav(
        source_media=source_media,
        start_s=source_trim_offset_s,
        duration_s=clip_duration_s,
        dest_wav=raw_wav,
        pad_s=1.0,
        cancel_event=cancel_event,
    )
    work_wav, _used_demucs = isolate_vocals_if_enabled(
        wav_path=wav_path,
        job_dir=job_dir,
        enabled=isolate_vocals,
        cancel_event=cancel_event,
    )
    used_vocal_enhance = False
    if isolate_vocals and not _used_demucs:
        work_wav = enhance_vocals_for_asr(wav_path, job_dir / "sub_vocals_enhanced.wav", cancel_event=cancel_event)
        used_vocal_enhance = work_wav != wav_path

    try:
        tr = transcribe_clip_audio(
            wav_path=work_wav,
            language=whisper_lang or None,
            initial_prompt=initial_prompt,
            clip_offset_s=lead_pad_s,
            clip_duration_s=clip_duration_s,
            cancel_event=cancel_event,
        )
        misdetected_lang = (
            not whisper_lang
            and tr.language
            and tr.language.lower() not in ("te", "hi", "ta", "ml", "en")
            and tr.language_probability < 0.85
        )
        if not _used_demucs and not used_vocal_enhance and (not tr.had_speech or misdetected_lang):
            enhanced_wav = enhance_vocals_for_asr(wav_path, job_dir / "sub_vocals_enhanced.wav", cancel_event=cancel_event)
            if enhanced_wav != wav_path:
                tr_retry = transcribe_clip_audio(
                    wav_path=enhanced_wav,
                    language=whisper_lang or None,
                    initial_prompt=initial_prompt,
                    clip_offset_s=lead_pad_s,
                    clip_duration_s=clip_duration_s,
                    cancel_event=cancel_event,
                )
                if tr_retry.had_speech and (
                    not tr.had_speech
                    or len(tr_retry.words) > len(tr.words)
                    or (misdetected_lang and tr_retry.language.lower() in ("te", "hi", "ta", "ml", "en"))
                ):
                    tr = tr_retry
                    work_wav = enhanced_wav
    except SubtitleComponentMissingError as exc:
        if lyrics_mode and active_lyrics is not None:
            # Pasted lyrics still work gracefully with proportional timing if faster-whisper absent
            aligned = align_blocks_to_whisper_words(active_lyrics, [], total_duration_s=clip_duration_s)
            if abs(off_clamped) > 1e-6:
                aligned = shift_lyric_timings(aligned, off_clamped)
            save_lyrics_cache(song, clip_start_s, clip_duration_s, aligned, cache_dir=cache_dir)
            ass_dest = job_dir / "subtitles.ass"
            generate_ass_file(
                aligned,
                ass_dest,
                style=style_key,  # type: ignore[arg-type]
                subpos=pos_key,
                song_title=song,
                notitle=notitle,
                beat_pulse=beat_pulse,
                beat_times_s=beat_times_s,
                backdrop=backdrop,
                format_mode=format_mode,
            )
            cache_note = " (lyrics from your earlier upload)" if from_cache else ""
            return SubtitlePrepResult(
                enabled=True,
                mode="cache" if from_cache else "lyrics",
                source="lyrics_cache" if from_cache else "lyrics_pasted",
                status_line=f"on (your lyrics, aligned to the audio, style {style_key}{cache_note})",
                confidence=100,
                language=hint_lang_clean,
                style=style_key,
                subpos=pos_key,
                offset_s=off_clamped,
                from_cache=from_cache,
                blocks=aligned,
                ass_path=ass_dest,
                warnings=[str(exc)],
            )
        return SubtitlePrepResult(
            enabled=False,
            mode="missing",
            source="missing",
            status_line="skipped (subtitle component faster-whisper is not installed)",
            style=style_key,
            subpos=pos_key,
            offset_s=off_clamped,
            warnings=[str(exc)],
        )

    if lyrics_mode and active_lyrics is not None:
        aligned = force_align_lyrics(
            active_lyrics,
            wav_path=work_wav,
            transcription=tr,
            clip_offset_s=lead_pad_s,
            clip_duration_s=clip_duration_s,
            language=tr.language or hint_lang_clean or None,
        )
        if abs(off_clamped) > 1e-6:
            aligned = shift_lyric_timings(aligned, off_clamped)
        aligned = _maybe_translit_blocks(aligned)
        save_lyrics_cache(song, clip_start_s, clip_duration_s, aligned, cache_dir=cache_dir)
        ass_dest = job_dir / "subtitles.ass"
        generate_ass_file(
            aligned,
            ass_dest,
            style=style_key,  # type: ignore[arg-type]
            subpos=pos_key,
            song_title=song,
            notitle=notitle,
            beat_pulse=beat_pulse,
            beat_times_s=beat_times_s,
            backdrop=backdrop,
            format_mode=format_mode,
        )
        cache_note = " (lyrics from your earlier upload)" if from_cache else ""
        return SubtitlePrepResult(
            enabled=True,
            mode="cache" if from_cache else "lyrics",
            source="lyrics_cache" if from_cache else "lyrics_pasted",
            status_line=f"on (your lyrics, aligned to the audio, style {style_key}{cache_note})",
            confidence=100,
            language=tr.language or hint_lang_clean,
            style=style_key,
            subpos=pos_key,
            offset_s=off_clamped,
            from_cache=from_cache,
            blocks=aligned,
            ass_path=ass_dest,
        )

    # Automatic audio-transcription mode
    phrases: list[LyricBlock] = []
    if tr.had_speech and tr.words:
        phrases = chunk_words_into_phrases(tr.words, clip_duration_s=clip_duration_s)

    if not phrases and hint_blocks:
        # Fallback to sliced YouTube captions when Whisper could not decode over loud music
        fallback_phrases = [
            LyricBlock(
                index=idx,
                telugu=b.telugu,
                english=b.english,
                start_s=max(0.0, float(b.start_s) - clip_start_s),
                end_s=min(clip_duration_s, max(0.2, float(b.end_s) - clip_start_s)),
                words=list(b.words or []),
                confidence=0.65,
            )
            for idx, b in enumerate(hint_blocks)
            if float(b.end_s) > clip_start_s and float(b.start_s) < (clip_start_s + clip_duration_s)
        ]
        if fallback_phrases:
            final_fb = shift_lyric_timings(fallback_phrases, off_clamped) if abs(off_clamped) > 1e-6 else fallback_phrases
            final_fb = _maybe_translit_blocks(final_fb)
            ass_dest = job_dir / "subtitles.ass"
            generate_ass_file(
                final_fb,
                ass_dest,
                style=style_key,
                subpos=pos_key,
                song_title=song,
                notitle=notitle,
                beat_pulse=beat_pulse,
                beat_times_s=beat_times_s,
                backdrop=backdrop,
                format_mode=format_mode,
            )
            return SubtitlePrepResult(
                enabled=True,
                mode="auto",
                source="youtube_captions_fallback",
                status_line=f"on (YouTube captions fallback, style {style_key})",
                confidence=65,
                language=hint_lang or metadata_language or "",
                style=style_key,
                subpos=pos_key,
                offset_s=off_clamped,
                blocks=final_fb,
                ass_path=ass_dest,
            )

    if not phrases:
        return SubtitlePrepResult(
            enabled=False,
            mode="instrumental",
            source="none",
            status_line="not added (no singing detected in this part)",
            confidence=0,
            language=tr.language,
            style=style_key,
            subpos=pos_key,
            offset_s=off_clamped,
        )

    phrases, cap_sim = crosscheck_with_youtube_captions(phrases, hint_blocks, similarity_threshold=0.75)
    conf_pct = compute_subtitle_confidence(tr, caption_similarity=cap_sim)

    from core.indic_text import has_any_indic_script

    eff_min_conf = int(min_confidence)
    if (
        not force_subs
        and (cap_sim is None or cap_sim < 0.35)
        and tr.mean_word_prob < 0.65
        and any(has_any_indic_script(p.telugu) for p in phrases)
    ):
        eff_min_conf = max(eff_min_conf, 72)

    if conf_pct < eff_min_conf and not force_subs:
        return SubtitlePrepResult(
            enabled=False,
            mode="skipped",
            source="whisper",
            status_line=f"Subtitles skipped: low confidence ({conf_pct}%). Send the link again with your lyrics under it, or add subs! to force them.",
            confidence=conf_pct,
            language=tr.language,
            style=style_key,
            subpos=pos_key,
            offset_s=off_clamped,
            blocks=phrases,
        )

    final_phrases = shift_lyric_timings(phrases, off_clamped) if abs(off_clamped) > 1e-6 else phrases
    final_phrases = _maybe_translit_blocks(final_phrases)
    ass_dest = job_dir / "subtitles.ass"
    generate_ass_file(
        final_phrases,
        ass_dest,
        style=style_key,  # type: ignore[arg-type]
        subpos=pos_key,
        song_title=song,
        notitle=notitle,
        beat_pulse=beat_pulse,
        beat_times_s=beat_times_s,
        backdrop=backdrop,
    )
    src_name = "whisper+caption_hint" if (cap_sim is not None and cap_sim >= 0.75) else "whisper"
    return SubtitlePrepResult(
        enabled=True,
        mode="auto",
        source=src_name,
        status_line=f"on (audio transcription, confidence {conf_pct}%, style {style_key})",
        confidence=conf_pct,
        language=tr.language,
        style=style_key,
        subpos=pos_key,
        offset_s=off_clamped,
        blocks=final_phrases,
        ass_path=ass_dest,
    )
