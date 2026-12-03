"""Audio extraction, optional vocal isolation, and faster-whisper transcription."""

from __future__ import annotations

import gc
import logging
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.ffmpeg_utils import JobCancelledError, run_ffmpeg

logger = logging.getLogger("meherr_reel_studio.transcribe")


class SubtitleComponentMissingError(ImportError):
    """Raised when optional ``faster-whisper`` subtitle dependencies are not installed."""


@dataclass(slots=True)
class WordTiming:
    """Single word timestamp returned by Whisper transcription or lyrics alignment."""

    word: str
    start_s: float
    end_s: float
    probability: float = 1.0
    emphasized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "probability": round(self.probability, 4),
            "emphasized": bool(self.emphasized),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WordTiming:
        return cls(
            word=str(data.get("word", "")),
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            probability=float(data.get("probability", 1.0)),
            emphasized=bool(data.get("emphasized", False)),
        )


@dataclass(slots=True)
class TranscriptionResult:
    """Structured result from Whisper audio transcription."""

    words: list[WordTiming] = field(default_factory=list)
    language: str = ""
    language_probability: float = 0.0
    model_used: str = ""
    device_used: str = ""
    vad_coverage: float = 0.0
    mean_word_prob: float = 0.0
    avg_no_speech_prob: float = 0.0
    avg_compression_ratio: float = 1.0
    had_speech: bool = False


def extract_clip_audio_wav(
    source_media: Path,
    start_s: float,
    duration_s: float,
    dest_wav: Path,
    pad_s: float = 1.0,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, float]:
    """Extract chosen window (+padding) as 16kHz mono WAV via FFmpeg.

    Returns ``(wav_path, lead_pad_s)`` where ``lead_pad_s`` is how much audio precedes
    the true window start so callers can shift timestamps back to ``[0, duration_s]``.
    """
    ext_start = max(0.0, float(start_s) - max(0.0, float(pad_s)))
    lead_pad_s = max(0.0, float(start_s) - ext_start)
    ext_dur = max(0.5, float(duration_s) + lead_pad_s + max(0.0, float(pad_s)))

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-ss",
        f"{ext_start:.3f}",
        "-i",
        str(source_media.resolve()),
        "-t",
        f"{ext_dur:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_f32le",
        str(dest_wav.resolve()),
    ]
    run_ffmpeg(cmd, total_duration_s=ext_dur, cancel_event=cancel_event)
    return dest_wav, round(lead_pad_s, 3)


def _has_sufficient_vram_for_demucs(min_free_gb: float = 2.8) -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return True  # CPU fallback is possible if demucs is installed
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        if free_gb < min_free_gb:
            logger.info("Skipping demucs vocal isolation: low GPU VRAM (%.2f GB free < %.1f GB).", free_gb, min_free_gb)
            return False
        return True
    except Exception:
        return True


def isolate_vocals_if_enabled(
    wav_path: Path,
    job_dir: Path,
    enabled: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, bool]:
    """Optionally isolate vocals with ``demucs``; skips gracefully if missing or low VRAM."""
    if not enabled:
        return wav_path, False
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled before vocal isolation.")

    try:
        import demucs  # noqa: F401
    except ImportError:
        logger.info("demucs not installed; skipping optional vocal isolation.")
        return wav_path, False

    if not _has_sufficient_vram_for_demucs():
        return wav_path, False

    demucs_out = job_dir / "demucs_out"
    demucs_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-o",
        str(demucs_out),
        str(wav_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            shell=False,
        )
        if proc.returncode == 0:
            matches = list(demucs_out.rglob("vocals.wav"))
            if matches and matches[0].is_file():
                logger.info("Using demucs isolated vocals: %s", matches[0].name)
                return matches[0], True
        logger.warning("demucs vocal isolation failed (rc=%s); using mixed audio.", proc.returncode)
    except Exception as exc:
        logger.warning("demucs vocal isolation skipped (%s); using mixed audio.", exc)
    return wav_path, False


def enhance_vocals_for_asr(
    wav_path: Path,
    dest_wav: Path,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Apply a fast FFmpeg vocal-bandpass + dynamic norm filter to suppress BGM/drums for ASR."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled before vocal enhancement.")
    try:
        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(wav_path.resolve()),
            "-af",
            "highpass=f=180,lowpass=f=4200,acompressor=threshold=-20dB:ratio=3:attack=5:release=80,dynaudnorm=f=150:g=15",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_f32le",
            str(dest_wav.resolve()),
        ]
        run_ffmpeg(cmd, total_duration_s=60.0, cancel_event=cancel_event)
        if dest_wav.is_file() and dest_wav.stat().st_size > 256:
            logger.info("Using FFmpeg vocal-clarity pre-filter: %s", dest_wav.name)
            return dest_wav
    except JobCancelledError:
        raise
    except Exception as exc:
        logger.debug("FFmpeg vocal-clarity pre-filter skipped (%s)", exc)
    return wav_path


def _is_cuda_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "cuda", "cublas", "cudnn", "alloc"))


def _release_whisper_memory() -> None:
    """Force garbage collection and empty CUDA cache so NVENC gets full VRAM."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _register_nvidia_dll_dirs() -> None:
    """Add pip-installed ``nvidia/*/bin`` DLL folders on Windows so CTranslate2 finds cuBLAS/cuDNN."""
    if sys.platform != "win32":
        return
    import os

    sp_dir = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not sp_dir.is_dir():
        return
    for bin_dir in sp_dir.glob("*/bin"):
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
            bin_str = str(bin_dir)
            if bin_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


def _detect_cuda_available() -> bool:
    try:
        _register_nvidia_dll_dirs()
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            try:
                ctypes.WinDLL("cublas64_12.dll")
            except OSError as exc:
                logger.warning("CUDA detected but cublas64_12.dll could not be loaded (%s); using CPU.", exc)
                return False
        return True
    except Exception:
        return False


def _compute_vad_coverage(spans: list[tuple[float, float]], clip_duration_s: float) -> float:
    if not spans or clip_duration_s <= 0:
        return 0.0
    clamped = sorted((max(0.0, s), min(clip_duration_s, e)) for s, e in spans if e > 0.0 and s < clip_duration_s)
    if not clamped:
        return 0.0
    merged: list[tuple[float, float]] = [clamped[0]]
    for s, e in clamped[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    covered = sum(max(0.0, e - s) for s, e in merged)
    return max(0.0, min(1.0, covered / clip_duration_s))


def _load_audio_input(wav_path: Path) -> Any:
    """Load 16kHz mono float32 audio via scipy/ffmpeg to bypass PyAV ``metadata_errors``."""
    import numpy as np

    try:
        from scipy.io import wavfile

        sr, data = wavfile.read(str(wav_path))
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            if info.min < 0:
                arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
            else:
                mid = (info.max + 1) / 2.0
                arr = (arr.astype(np.float32) - mid) / mid
        else:
            arr = arr.astype(np.float32, copy=False)
        if sr == 16000 and arr.size > 0:
            return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        pass

    try:
        if wav_path.is_file() and wav_path.stat().st_size > 256:
            from core.beat_utils import decode_audio_mono_16k

            arr, _sr = decode_audio_mono_16k(wav_path, sample_rate=16000)
            if arr.size > 0:
                return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        pass

    return str(wav_path)


def _collect_words_from_segments(
    segments_list: list[Any],
    clip_offset_s: float,
    clip_duration_s: float,
    max_no_speech: float = 0.92,
    max_comp_ratio: float = 2.8,
) -> tuple[list[WordTiming], list[tuple[float, float]], list[float], list[float]]:
    """Extract clamped ``WordTiming`` items from Whisper segments."""
    words: list[WordTiming] = []
    speech_spans: list[tuple[float, float]] = []
    no_speech_probs: list[float] = []
    comp_ratios: list[float] = []

    for seg in segments_list:
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        comp_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
        no_speech_probs.append(no_speech)
        comp_ratios.append(comp_ratio)

        if no_speech > max_no_speech or comp_ratio > max_comp_ratio:
            continue

        seg_start = float(getattr(seg, "start", 0.0)) - clip_offset_s
        seg_end = float(getattr(seg, "end", seg_start + 0.5)) - clip_offset_s
        if seg_end > 0.0 and seg_start < clip_duration_s:
            speech_spans.append((seg_start, seg_end))

        seg_words = list(getattr(seg, "words", None) or [])
        if seg_words:
            for w in seg_words:
                txt = str(getattr(w, "word", "") or "").strip()
                if not txt:
                    continue
                ws = float(getattr(w, "start", 0.0)) - clip_offset_s
                we = float(getattr(w, "end", ws + 0.15)) - clip_offset_s
                prob = float(getattr(w, "probability", 0.7) or 0.0)
                if we <= 0.0 or ws >= clip_duration_s:
                    continue
                ws_clamped = max(0.0, ws)
                we_clamped = min(clip_duration_s, max(ws_clamped + 0.04, we))
                words.append(
                    WordTiming(
                        word=txt,
                        start_s=round(ws_clamped, 3),
                        end_s=round(we_clamped, 3),
                        probability=max(0.0, min(1.0, prob)),
                    )
                )
        else:
            raw_txt = str(getattr(seg, "text", "") or "").strip()
            toks = [t for t in raw_txt.split() if t]
            if toks and seg_end > 0.0 and seg_start < clip_duration_s:
                s0 = max(0.0, seg_start)
                s1 = min(clip_duration_s, max(s0 + 0.2, seg_end))
                step = (s1 - s0) / len(toks)
                for idx, tok in enumerate(toks):
                    ws_c = s0 + idx * step
                    we_c = min(clip_duration_s, max(ws_c + 0.04, ws_c + step * 0.92))
                    words.append(
                        WordTiming(
                            word=tok,
                            start_s=round(ws_c, 3),
                            end_s=round(we_c, 3),
                            probability=0.65,
                        )
                    )

    return words, speech_spans, no_speech_probs, comp_ratios


def transcribe_clip_audio(
    wav_path: Path,
    language: str | None = None,
    initial_prompt: str = "",
    clip_offset_s: float = 0.0,
    clip_duration_s: float = 30.0,
    cancel_event: threading.Event | None = None,
) -> TranscriptionResult:
    """Transcribe 16kHz clip audio with ``faster-whisper`` and free GPU memory right after.

    Model fallback order on CUDA:
      ``large-v3`` (``int8_float16``) -> CUDA OOM -> ``medium`` (``int8_float16``) -> ``medium`` on ``cpu`` (``int8``).
    """
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Job cancelled before transcription.")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SubtitleComponentMissingError(
            "Subtitle component (faster-whisper) is not installed. Run: pip install -r requirements.txt"
        ) from exc

    lang_clean = (language or "").strip().split("-")[0].split("_")[0].lower() or None
    audio_input = _load_audio_input(wav_path)
    has_cuda = _detect_cuda_available()
    attempts: list[tuple[str, str, str]] = (
        [
            ("large-v3", "cuda", "int8_float16"),
            ("medium", "cuda", "int8_float16"),
            ("medium", "cpu", "int8"),
        ]
        if has_cuda
        else [("medium", "cpu", "int8")]
    )

    last_exc: Exception | None = None
    for model_name, device, compute_type in attempts:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Job cancelled during transcription.")
        model = None
        try:
            logger.info("Loading faster-whisper model=%s device=%s compute=%s", model_name, device, compute_type)
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            pass_configs: list[tuple[bool, dict[str, Any] | None, float]] = [
                (
                    True,
                    {"threshold": 0.22, "min_silence_duration_ms": 250, "speech_pad_ms": 250},
                    0.92,
                ),
                (False, None, 0.95),
            ]
            words: list[WordTiming] = []
            speech_spans: list[tuple[float, float]] = []
            no_speech_probs: list[float] = []
            comp_ratios: list[float] = []
            info = None

            for use_vad, vad_params, max_no_speech in pass_configs:
                kwargs: dict[str, Any] = {
                    "word_timestamps": True,
                    "vad_filter": use_vad,
                    "beam_size": 5,
                    "condition_on_previous_text": False,
                    "temperature": (0.0, 0.2, 0.4),
                    "no_speech_threshold": max_no_speech,
                    "language": lang_clean,
                    "initial_prompt": initial_prompt.strip() or None,
                }
                if use_vad and vad_params is not None:
                    kwargs["vad_parameters"] = vad_params

                segments_iter, info = model.transcribe(audio_input, **kwargs)
                segments_list = list(segments_iter)
                words, speech_spans, no_speech_probs, comp_ratios = _collect_words_from_segments(
                    segments_list,
                    clip_offset_s=clip_offset_s,
                    clip_duration_s=clip_duration_s,
                    max_no_speech=max_no_speech,
                )
                if words:
                    break
                if use_vad:
                    logger.info(
                        "Whisper VAD pass returned 0 words on %s (%s); retrying without VAD filter.",
                        model_name,
                        device,
                    )

            mean_prob = (
                sum(w.probability for w in words) / len(words)
                if words
                else 0.0
            )
            vad_cov = _compute_vad_coverage(speech_spans, clip_duration_s)
            det_lang = str(getattr(info, "language", lang_clean or "") or "")
            det_lang_prob = float(getattr(info, "language_probability", 0.9 if lang_clean else 0.0) or 0.0)

            return TranscriptionResult(
                words=words,
                language=det_lang,
                language_probability=max(0.0, min(1.0, det_lang_prob)),
                model_used=model_name,
                device_used=device,
                vad_coverage=vad_cov,
                mean_word_prob=mean_prob,
                avg_no_speech_prob=(sum(no_speech_probs) / len(no_speech_probs)) if no_speech_probs else 1.0,
                avg_compression_ratio=(sum(comp_ratios) / len(comp_ratios)) if comp_ratios else 1.0,
                had_speech=len(words) > 0,
            )
        except Exception as exc:
            last_exc = exc
            if _is_cuda_oom(exc) and device == "cuda":
                logger.warning("Whisper %s on CUDA failed (%s); falling back.", model_name, exc)
                continue
            if (model_name, device, compute_type) != attempts[-1]:
                logger.warning("Whisper %s (%s) failed (%s); trying fallback.", model_name, device, exc)
                continue
            raise
        finally:
            model = None
            segments_iter = None
            segments_list = None
            _release_whisper_memory()

    last_exc_to_raise = last_exc
    last_exc = None
    _release_whisper_memory()
    if last_exc_to_raise is not None:
        raise last_exc_to_raise
    return TranscriptionResult()
