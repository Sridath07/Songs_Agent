"""Long-polling Telegram bot for one-tap continuous 30s Reels."""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest, Conflict, NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.ext import (
    Application,
    ApplicationBuilder,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)
from telegram.request import HTTPXRequest

from bot.config import (
    ConfigError,
    ServerConfig,
    configure_bot_logging,
    load_server_config,
    redact_secrets,
    save_server_config,
)
from bot.formatting import (
    DiskSpaceError,
    extract_first_youtube_url,
    extract_url_and_lyrics,
    extract_youtube_video_id,
    format_caption_only_html,
    format_hashtags_only_html,
    format_timeframe_message,
    format_user_error,
    parse_overrides,
)
from config.constants import (
    BOT_JOBS_PATH,
    BOT_LOCK_PATH,
    GRAIN_DEFAULT,
    GRAIN_MAX,
    MIN_FREE_DISK_GB,
    PROJECT_ROOT,
    get_format_spec,
    SERVER_CONFIG_PATH,
    TMP_ROOT,
)
from core.captions import format_clip_clock
from core.ffmpeg_utils import (
    JobCancelledError,
    cancel_active_subprocesses,
    detect_nvenc,
    diagnose_nvenc,
    job_temp_dir,
    load_filter_preset,
)
from core.pipeline import JobResult, clean_song_title, run_one_tap
from core.subtitle_style import run_subtitle_selftest
from core.youtube_clipper import extract_youtube_info, find_candidate_windows

logger = logging.getLogger("meherr_reel_studio.bot")

_CALLBACK_RE = re.compile(
    r"^(?:(next|solid|blur|grain|nohook|hookon|dup|requeue|bzoom|viz|float):([A-Za-z0-9_-]{1,32})|"
    r"(dur):([A-Za-z0-9_-]{1,32}):(20|30|45)|"
    r"(look):([A-Za-z0-9_-]{1,32}):(default|noir|warm|cold)|"
    r"(pick):([A-Za-z0-9_-]{1,32}):([1-5]|cancel)|"
    r"(bld):([A-Za-z0-9_-]{1,32}):([A-Za-z0-9_]+)|"
    r"(hist):(send|del|delok|cancel):([A-Za-z0-9_-]{1,32})|"
    r"(cleanup):(confirm|cancel):([A-Za-z0-9_-]{1,32}))$"
)
_LOOK_KEY_TO_NAME = {
    "default": "Meherr Dark (Default)",
    "noir": "Noir",
    "warm": "Warm Ember",
    "cold": "Cold Teal",
}
_LOOK_SHORT_LABELS = {
    "Meherr Dark (Default)": "Meherr Dark",
    "Noir": "Noir",
    "Warm Ember": "Warm Ember",
    "Cold Teal": "Cold Teal",
}
_DUPLICATE_WINDOW_S = 3600.0
_PROGRESS_THROTTLE_S = 3.0


class BotLockError(RuntimeError):
    """Raised when another active bot instance holds the PID lock."""


def is_pid_running(pid: int) -> bool:
    """Return True if ``pid`` is currently alive on Windows (or POSIX)."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_lock_pid(lock_path: Path = BOT_LOCK_PATH) -> int | None:
    """Read PID from ``.tmp/bot.lock`` if present and valid."""
    if not lock_path.is_file():
        return None
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        if raw.startswith("{"):
            data = json.loads(raw)
            return int(data.get("pid", 0)) or None
        return int(raw)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def acquire_bot_lock(lock_path: Path = BOT_LOCK_PATH) -> Path:
    """Acquire PID-based single-instance lock, ignoring stale locks."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    existing_pid = read_lock_pid(lock_path)
    if existing_pid is not None and existing_pid != os.getpid():
        if is_pid_running(existing_pid):
            raise BotLockError(
                f"Another Meherr Reel Bot instance is already running (PID {existing_pid})."
            )
        logger.warning("Ignoring stale bot.lock from dead PID %d.", existing_pid)

    payload = {
        "pid": os.getpid(),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    lock_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return lock_path


def release_bot_lock(lock_path: Path = BOT_LOCK_PATH) -> None:
    """Release ``.tmp/bot.lock`` only if owned by the current PID."""
    pid = read_lock_pid(lock_path)
    if pid == os.getpid():
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def check_free_disk_gb(path: Path = PROJECT_ROOT) -> float:
    """Return free disk space in gigabytes for the filesystem containing ``path``."""
    target = path if path.exists() else PROJECT_ROOT
    usage = shutil.disk_usage(target)
    return usage.free / (1024 ** 3)


def ensure_min_disk_space(min_gb: float = MIN_FREE_DISK_GB, path: Path = PROJECT_ROOT) -> float:
    """Raise ``DiskSpaceError`` if available disk space is under ``min_gb``."""
    free_gb = check_free_disk_gb(path)
    if free_gb < min_gb:
        raise DiskSpaceError(
            f"Low disk space ({free_gb:.1f} GB free; at least {min_gb:.1f} GB required)."
        )
    return free_gb


@dataclass(slots=True)
class StoredJob:
    """Persistent job record saved to ``.tmp/jobs.json``."""

    job_id: str
    chat_id: int
    user_id: int
    url: str
    video_id: str
    overrides: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued | running | completed | failed | cancelled
    created_ts: float = field(default_factory=time.time)
    completed_ts: float | None = None
    title: str = ""
    song: str = ""
    error: str = ""
    candidates: list[dict[str, Any]] = field(default_factory=list)
    option_index: int = 1
    from_try_another: bool = False
    folder_path: str = ""
    reel_path: str = ""
    telegram_reel_path: str = ""
    cover_path: str = ""
    short_caption: str = ""
    poetic_caption: str = ""
    cta_caption: str = ""
    hashtags_line: str = ""
    source_duration_s: float = 0.0
    clip_duration_s: float = 0.0
    telegram_skip_reason: str = ""
    subtitles_requested: bool = False
    subtitles_status: str = "off"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoredJob:
        return cls(
            job_id=str(data["job_id"]),
            chat_id=int(data["chat_id"]),
            user_id=int(data["user_id"]),
            url=str(data["url"]),
            video_id=str(data.get("video_id", "")),
            overrides=dict(data.get("overrides") or {}),
            status=str(data.get("status", "failed")),
            created_ts=float(data.get("created_ts", time.time())),
            completed_ts=float(data["completed_ts"]) if data.get("completed_ts") is not None else None,
            title=str(data.get("title", "")),
            song=str(data.get("song", "")),
            error=str(data.get("error", "")),
            candidates=list(data.get("candidates") or []),
            option_index=int(data.get("option_index", 1)),
            from_try_another=bool(data.get("from_try_another", False)),
            folder_path=str(data.get("folder_path", "")),
            reel_path=str(data.get("reel_path", "")),
            telegram_reel_path=str(data.get("telegram_reel_path", "")),
            cover_path=str(data.get("cover_path", "")),
            short_caption=str(data.get("short_caption", "")),
            poetic_caption=str(data.get("poetic_caption", "")),
            cta_caption=str(data.get("cta_caption", "")),
            hashtags_line=str(data.get("hashtags_line", "")),
            source_duration_s=float(data.get("source_duration_s", 0.0)),
            clip_duration_s=float(data.get("clip_duration_s", 0.0)),
            telegram_skip_reason=str(data.get("telegram_skip_reason", "")),
            subtitles_requested=bool(data.get("subtitles_requested", False)),
            subtitles_status=str(data.get("subtitles_status", "off")),
        )


class JobStore:
    """Thread-safe JSON persistence for job history, candidates, and crash recovery."""

    def __init__(self, path: Path = BOT_JOBS_PATH, max_records: int = 100) -> None:
        self.path = path
        self.max_records = max_records
        self._lock = threading.Lock()
        self.jobs: dict[str, StoredJob] = {}
        self.order: list[str] = []
        self.last_completed_job_id: str | None = None
        self.load()

    def load(self) -> None:
        with self._lock:
            self.jobs.clear()
            self.order.clear()
            self.last_completed_job_id = None
            if not self.path.is_file():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed reading %s (%s); starting fresh store.", self.path, exc)
                return
            self.last_completed_job_id = raw.get("last_completed_job_id")
            for item in raw.get("jobs", []):
                try:
                    sj = StoredJob.from_dict(item)
                    self.jobs[sj.job_id] = sj
                    self.order.append(sj.job_id)
                except Exception:
                    continue

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep most recent max_records jobs
        if len(self.order) > self.max_records:
            drop_ids = self.order[: len(self.order) - self.max_records]
            self.order = self.order[-self.max_records :]
            for jid in drop_ids:
                self.jobs.pop(jid, None)
        payload = {
            "last_completed_job_id": self.last_completed_job_id,
            "jobs": [self.jobs[jid].to_dict() for jid in self.order if jid in self.jobs],
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.path)

    def upsert(self, job: StoredJob) -> None:
        with self._lock:
            if job.job_id not in self.jobs:
                self.order.append(job.job_id)
            self.jobs[job.job_id] = job
            if job.status == "completed":
                self.last_completed_job_id = job.job_id
            self._save_locked()

    def get(self, job_id: str) -> StoredJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def get_last_completed(self) -> StoredJob | None:
        with self._lock:
            if self.last_completed_job_id and self.last_completed_job_id in self.jobs:
                return self.jobs[self.last_completed_job_id]
            for jid in reversed(self.order):
                job = self.jobs.get(jid)
                if job and job.status == "completed":
                    return job
            return None

    def find_recent_duplicate(
        self,
        url: str,
        video_id: str | None,
        window_s: float = _DUPLICATE_WINDOW_S,
        now_ts: float | None = None,
    ) -> StoredJob | None:
        now = time.time() if now_ts is None else now_ts
        with self._lock:
            for jid in reversed(self.order):
                job = self.jobs.get(jid)
                if not job:
                    continue
                if job.status in ("failed", "cancelled"):
                    continue
                same_target = (video_id and job.video_id == video_id) or (job.url == url)
                if not same_target:
                    continue
                ref_ts = job.completed_ts or job.created_ts
                if job.status in ("queued", "running") or (now - ref_ts) <= window_s:
                    return job
            return None

    def restore_interrupted(self) -> list[StoredJob]:
        """Mark any queued/running jobs left over from an ungraceful exit as failed."""
        interrupted: list[StoredJob] = []
        with self._lock:
            changed = False
            for jid in self.order:
                job = self.jobs.get(jid)
                if job and job.status in ("queued", "running"):
                    job.status = "failed"
                    job.error = "Interrupted by bot restart."
                    job.completed_ts = time.time()
                    interrupted.append(job)
                    changed = True
            if changed:
                self._save_locked()
        return interrupted


@dataclass(slots=True)
class QueuedJob:
    """In-memory work item waiting in or executing on the single worker."""

    job_id: str
    chat_id: int
    user_id: int
    url: str
    video_id: str
    overrides: dict[str, Any]
    progress_message_id: int | None
    from_try_another: bool = False
    stage: str = "Queued"
    percent: int = 0
    title: str = ""
    started_ts: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass(slots=True)
class PendingPick:
    """Top-5 candidate windows awaiting user selection before rendering."""

    pick_id: str
    chat_id: int
    user_id: int
    url: str
    title: str
    song: str
    video_duration_s: float
    overrides: dict[str, Any]
    candidates: list[dict[str, Any]]
    message_id: int | None = None
    created_ts: float = field(default_factory=time.time)


@dataclass(slots=True)
class ReadyFolderEntry:
    """One packaged reel directory in ``ready_to_post/``."""

    ref_id: str
    folder_path: Path
    title: str
    song: str
    created_at: str
    total_bytes: int
    reel_mb: float
    tg_mb: float
    info: dict[str, Any]
    caption_text: str


def build_result_keyboard(
    job_id: str,
    backdrop: str = "blur",
    nohook: bool = False,
    duration: int = 30,
    look: str = "Meherr Dark (Default)",
) -> InlineKeyboardMarkup:
    """Attach inline keyboard to MESSAGE 4 only."""
    backdrop_btn = (
        InlineKeyboardButton("Blur backdrop", callback_data=f"blur:{job_id}")
        if backdrop == "solid"
        else InlineKeyboardButton("Solid backdrop", callback_data=f"solid:{job_id}")
    )
    row1 = [
        InlineKeyboardButton("Try another part", callback_data=f"next:{job_id}"),
        backdrop_btn,
        InlineKeyboardButton("More grain", callback_data=f"grain:{job_id}"),
    ]

    hook_btn = (
        InlineKeyboardButton("With hook", callback_data=f"hookon:{job_id}")
        if nohook
        else InlineKeyboardButton("No hook", callback_data=f"nohook:{job_id}")
    )
    dur_choices = [d for d in (20, 30, 45) if d != int(round(duration))][:2]
    row2 = [hook_btn] + [
        InlineKeyboardButton(f"{d}s", callback_data=f"dur:{job_id}:{d}") for d in dur_choices
    ]

    cur_look_norm = look or "Meherr Dark (Default)"
    row3 = [
        InlineKeyboardButton(label, callback_data=f"look:{job_id}:{key}")
        for key, full_name in _LOOK_KEY_TO_NAME.items()
        for label in (_LOOK_SHORT_LABELS[full_name],)
        if full_name != cur_look_norm
    ][:3]

    row4 = [
        InlineKeyboardButton("+BeatZoom", callback_data=f"bzoom:{job_id}"),
        InlineKeyboardButton("+Viz", callback_data=f"viz:{job_id}"),
        InlineKeyboardButton("+Float Subs", callback_data=f"float:{job_id}"),
    ]

    return InlineKeyboardMarkup([row1, row2, row3, row4])


@dataclass
class PendingBuild:
    """In-memory tap-only build configurator state."""

    build_id: str
    chat_id: int
    user_id: int
    query_or_url: str
    overrides: dict[str, Any]
    image_path: str = ""
    image_paths: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


def _format_build_card(pb: PendingBuild) -> tuple[str, InlineKeyboardMarkup]:
    """Render the tap-only Options Card text and inline keyboard."""
    ov = pb.overrides
    fmt_mode = str(ov.get("format_mode") or "reel").lower()
    dur = int(ov.get("duration", 30) or 30)
    look_raw = str(ov.get("look") or "default")
    look_disp = _LOOK_SHORT_LABELS.get(look_raw, look_raw.title())
    subs_on = bool(ov.get("subs", bool(pb.image_path)))
    sub_pos = str(ov.get("sub_pos") or ("float" if pb.image_path else "below")).lower()
    text_fmt = str(ov.get("text_format") or "auto").lower()
    quote_txt = str(ov.get("quote_text") or "").strip()
    if quote_txt:
        subs_on = False
    bzoom = bool(ov.get("beat_zoom", False))
    viz = bool(ov.get("visualizer", False))
    czoom = bool(ov.get("char_zoom", False))
    slomo = bool(ov.get("slowmo", False))
    rev = bool(ov.get("reverb", False))
    hook_auto = str(ov.get("hook_text", "")).lower() in ("auto", "bait")

    fmt_disp = {"reel": "Reel 9:16", "post": "Post 4:5", "square": "Square 1:1"}.get(fmt_mode, "Reel 9:16")
    lang_disp = {
        "auto": "Auto",
        "te": "Pure Telugu",
        "te_en": "Telugu in English",
        "hi": "Pure Hindi",
        "hi_en": "Hindi in English",
        "ta": "Tamil",
        "ml": "Malayalam",
        "en": "English",
    }.get(text_fmt, text_fmt)
    if len(pb.image_paths) > 1:
        src_line = f"🖼 {len(pb.image_paths)} Photos (Beat Crossfade) + 🎵 {pb.query_or_url}"
    elif pb.image_path:
        src_line = f"🖼 Photo + 🎵 {pb.query_or_url}"
    else:
        src_line = f"🎬 {pb.query_or_url}"
    subs_label = "Quote Mode" if quote_txt else ("Off" if not subs_on else ("Floating" if sub_pos == "float" else "Classic"))
    opt_fx = [lbl for lbl, on in (("CharZoom", czoom), ("SlowMo", slomo), ("Reverb", rev)) if on]
    fx_line = f"\n🎞 Optional FX: {', '.join(opt_fx)}" if opt_fx else ""
    quote_line = f"\n💬 Quote: \"{quote_txt[:60]}\"" if quote_txt else ""
    text = (
        f"🎛 Tap-Only Reel Builder\n"
        f"{src_line}\n\n"
        f"📐 Format: {fmt_disp} | ⏱ Duration: {dur}s | 🎨 Look: {look_disp}\n"
        f"💬 Subs: {subs_label} | 🌐 Script: {lang_disp}\n"
        f"⚡ BeatZoom: {'ON' if bzoom else 'OFF'} | 📊 Viz: {'ON' if viz else 'OFF'} | "
        f"🪝 Hook: {'Auto' if hook_auto else 'Title'}{fx_line}{quote_line}"
    )

    def _chk(label: str, active: bool) -> str:
        return f"{label} ✓" if active else label

    bid = pb.build_id
    row_fmt = [
        InlineKeyboardButton(_chk("🎬 Reel 9:16", fmt_mode == "reel"), callback_data=f"bld:{bid}:fmt_reel"),
        InlineKeyboardButton(_chk("🖼 Post 4:5", fmt_mode == "post"), callback_data=f"bld:{bid}:fmt_post"),
        InlineKeyboardButton(_chk("⬜ 1:1", fmt_mode == "square"), callback_data=f"bld:{bid}:fmt_square"),
    ]
    row_dur = [
        InlineKeyboardButton(_chk("15s", dur == 15), callback_data=f"bld:{bid}:dur15"),
        InlineKeyboardButton(_chk("30s", dur == 30), callback_data=f"bld:{bid}:dur30"),
        InlineKeyboardButton(_chk("45s", dur == 45), callback_data=f"bld:{bid}:dur45"),
    ]
    row_look = [
        InlineKeyboardButton(_chk("Dark", look_raw in ("default", "Meherr Dark (Default)")), callback_data=f"bld:{bid}:look_default"),
        InlineKeyboardButton(_chk("Noir", look_raw.lower() == "noir"), callback_data=f"bld:{bid}:look_noir"),
        InlineKeyboardButton(_chk("Warm", look_raw in ("warm", "Warm Ember")), callback_data=f"bld:{bid}:look_warm"),
        InlineKeyboardButton(_chk("Teal", look_raw in ("cold", "teal", "Cold Teal")), callback_data=f"bld:{bid}:look_cold"),
    ]
    row_subs = [
        InlineKeyboardButton(_chk("Subs Off", not subs_on and not quote_txt), callback_data=f"bld:{bid}:subs_off"),
        InlineKeyboardButton(_chk("Classic", subs_on and sub_pos != "float"), callback_data=f"bld:{bid}:subs_classic"),
        InlineKeyboardButton(_chk("Floating", subs_on and sub_pos == "float"), callback_data=f"bld:{bid}:subs_float"),
        InlineKeyboardButton(_chk("Quote", bool(quote_txt)), callback_data=f"bld:{bid}:quote"),
    ]
    row_lang1 = [
        InlineKeyboardButton(_chk("Auto", text_fmt == "auto"), callback_data=f"bld:{bid}:tf_auto"),
        InlineKeyboardButton(_chk("తెలుగు", text_fmt == "te"), callback_data=f"bld:{bid}:tf_te"),
        InlineKeyboardButton(_chk("Te→En", text_fmt == "te_en"), callback_data=f"bld:{bid}:tf_te_en"),
        InlineKeyboardButton(_chk("हिन्दी", text_fmt == "hi"), callback_data=f"bld:{bid}:tf_hi"),
        InlineKeyboardButton(_chk("Hi→En", text_fmt == "hi_en"), callback_data=f"bld:{bid}:tf_hi_en"),
    ]
    row_lang2 = [
        InlineKeyboardButton(_chk("தமிழ்", text_fmt == "ta"), callback_data=f"bld:{bid}:tf_ta"),
        InlineKeyboardButton(_chk("മലയാളം", text_fmt == "ml"), callback_data=f"bld:{bid}:tf_ml"),
        InlineKeyboardButton(_chk("English", text_fmt == "en"), callback_data=f"bld:{bid}:tf_en"),
    ]
    row_fx = [
        InlineKeyboardButton(_chk("BeatZoom", bzoom), callback_data=f"bld:{bid}:bzoom"),
        InlineKeyboardButton(_chk("Viz", viz), callback_data=f"bld:{bid}:viz"),
        InlineKeyboardButton(_chk("Hook:Auto", hook_auto), callback_data=f"bld:{bid}:hook_auto"),
    ]
    row_opt = [
        InlineKeyboardButton(_chk("CharZoom", czoom), callback_data=f"bld:{bid}:czoom"),
        InlineKeyboardButton(_chk("SlowMo", slomo), callback_data=f"bld:{bid}:slowmo"),
        InlineKeyboardButton(_chk("Reverb", rev), callback_data=f"bld:{bid}:reverb"),
    ]
    row_go = [
        InlineKeyboardButton("🚀 Render Now", callback_data=f"bld:{bid}:render"),
        InlineKeyboardButton("❌ Cancel", callback_data=f"bld:{bid}:cancel"),
    ]
    return text, InlineKeyboardMarkup([row_fmt, row_dur, row_look, row_subs, row_lang1, row_lang2, row_fx, row_opt, row_go])


def scan_ready_to_post_folders(ready_root: Path, limit: int = 20) -> list[ReadyFolderEntry]:
    """Scan ``ready_to_post/`` folders newest-first."""
    if not ready_root.exists():
        return []
    dirs = sorted(
        [p for p in ready_root.iterdir() if p.is_dir() and not p.name.startswith(".")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    entries: list[ReadyFolderEntry] = []
    for folder in dirs[:limit]:
        info: dict[str, Any] = {}
        info_file = folder / "info.json"
        if info_file.is_file():
            try:
                info = json.loads(info_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                info = {}
        cap_file = folder / "caption.txt"
        cap_txt = cap_file.read_text(encoding="utf-8", errors="replace") if cap_file.is_file() else ""
        reel_file = folder / "reel.mp4"
        tg_file = folder / "reel_telegram.mp4"
        total_bytes = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        reel_mb = (reel_file.stat().st_size / (1024 * 1024)) if reel_file.is_file() else 0.0
        tg_mb = (tg_file.stat().st_size / (1024 * 1024)) if tg_file.is_file() else 0.0
        entries.append(
            ReadyFolderEntry(
                ref_id=uuid.uuid4().hex[:8],
                folder_path=folder,
                title=str(info.get("title") or folder.name),
                song=str(info.get("song") or info.get("title") or folder.name),
                created_at=str(info.get("created_at") or folder.name[:15]),
                total_bytes=total_bytes,
                reel_mb=reel_mb,
                tg_mb=tg_mb,
                info=info,
                caption_text=cap_txt,
            )
        )
    return entries


def parse_caption_txt(text: str) -> tuple[str, str]:
    """Extract ``(caption, hashtags)`` from a packaged ``caption.txt`` file."""
    sections: dict[str, list[str]] = {}
    current_key = ""
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("=== ") and stripped.endswith(" ==="):
            current_key = stripped.strip("= ").upper()
            sections[current_key] = []
        elif current_key:
            sections[current_key].append(line)

    poetic = "\n".join(sections.get("CAPTION VARIANT 2 (POETIC)", [])).strip()
    short = "\n".join(sections.get("CAPTION VARIANT 1 (SHORT)", [])).strip()
    caption = poetic or short or "Dark edit."
    hashtags = ""
    for key, lines in sections.items():
        if key.startswith("HASHTAGS"):
            hashtags = " ".join(ln.strip() for ln in lines if ln.strip()).strip()
            break
    if not hashtags:
        hashtags = "#meherrverse #telugusongs #aestheticedits #reelsindia"
    return caption, hashtags


def detect_top_candidates_for_picker(
    url: str,
    duration_s: float,
    max_video_duration_s: float,
) -> tuple[str, str, float, list[dict[str, Any]]]:
    """Extract metadata and rank top 5 windows without rendering video yet."""
    meta = extract_youtube_info(url, max_duration_s=max_video_duration_s)
    song = clean_song_title(meta.title, meta.channel)
    with job_temp_dir("pick") as jdir:
        cands = find_candidate_windows(
            metadata=meta,
            duration_s=duration_s,
            job_dir=jdir,
            top_k=5,
        )
    return meta.title, song, meta.duration_s, [c.to_dict() for c in cands]


async def tg_retry(
    call: Callable[..., Awaitable[Any]],
    *args: Any,
    max_attempts: int = 4,
    **kwargs: Any,
) -> Any:
    """Call an async Telegram API method with rate-limit and network backoff retries."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return await call(*args, **kwargs)
        except BadRequest:
            # BadRequest inherits from NetworkError in python-telegram-bot; do not retry
            raise
        except RetryAfter as exc:
            if attempt >= max_attempts:
                raise
            wait_s = float(getattr(exc, "retry_after", 3.0)) + 0.5
            logger.warning("Telegram RetryAfter %.1fs (attempt %d/%d)", wait_s, attempt, max_attempts)
            await asyncio.sleep(wait_s)
        except (TimedOut, NetworkError) as exc:
            if attempt >= max_attempts:
                raise
            wait_s = float(min(15, 2 ** (attempt - 1)))
            logger.warning(
                "Telegram network/timeout error (%s), retrying in %.1fs (attempt %d/%d)",
                exc.__class__.__name__,
                wait_s,
                attempt,
                max_attempts,
            )
            await asyncio.sleep(wait_s)


async def deliver_reel_messages(
    bot: Bot,
    chat_id: int,
    job_id: str,
    telegram_reel_path: Path | None,
    cover_path: Path | None,
    short_caption: str,
    hashtags_line: str,
    song: str,
    start_s: float,
    end_s: float,
    source: str,
    video_duration_s: float,
    clip_duration_s: float,
    subtitles_status: str = "off",
    option_index: int = 1,
    total_options: int = 5,
    show_option_line: bool = False,
    telegram_skip_reason: str = "",
    progress_message_id: int | None = None,
    backdrop: str = "blur",
    nohook: bool = False,
    duration: int = 30,
    look: str = "Meherr Dark (Default)",
    format_mode: str = "reel",
) -> None:
    """Send the exact 4 messages in strict order (awaiting each) and delete progress message.

    Order:
      1. VIDEO (`reel_telegram.mp4`, NO caption; fallback `send_document`; on failure send 1 error, keep folder)
      2. CAPTION alone inside one `<pre><code>` HTML code block
      3. HASHTAGS alone inside one `<pre><code>` HTML code block
      4. TIME FRAME (plain text `Song:` / `Trimmed from:` / `Subtitles:` + optional `Option N of M` + inline keyboard)
    """
    from config.constants import get_format_spec

    fmt_spec = get_format_spec(format_mode)
    vid_w = int(fmt_spec["width"])
    vid_h = int(fmt_spec["height"])

    delivered_msg_ids: list[int] = []
    # MESSAGE 1: VIDEO (no caption; fresh file handles opened per retry attempt)
    if telegram_reel_path is not None and Path(telegram_reel_path).is_file():
        video_sent = False
        last_err: Exception | None = None
        vid_file = Path(telegram_reel_path)
        thumb_path = Path(cover_path) if cover_path and Path(cover_path).is_file() else None

        async def _send_video_once() -> Any:
            with open(vid_file, "rb") as vf:
                if thumb_path is not None:
                    with open(thumb_path, "rb") as tf:
                        return await bot.send_video(
                            chat_id=chat_id,
                            video=vf,
                            supports_streaming=True,
                            width=vid_w,
                            height=vid_h,
                            duration=max(1, int(round(clip_duration_s))),
                            thumbnail=tf,
                            connect_timeout=30.0,
                            read_timeout=120.0,
                            write_timeout=300.0,
                            pool_timeout=30.0,
                        )
                else:
                    return await bot.send_video(
                        chat_id=chat_id,
                        video=vf,
                        supports_streaming=True,
                        width=vid_w,
                        height=vid_h,
                        duration=max(1, int(round(clip_duration_s))),
                        connect_timeout=30.0,
                        read_timeout=120.0,
                        write_timeout=300.0,
                        pool_timeout=30.0,
                    )

        async def _send_document_once() -> Any:
            with open(vid_file, "rb") as df:
                if thumb_path is not None:
                    with open(thumb_path, "rb") as tf:
                        return await bot.send_document(
                            chat_id=chat_id,
                            document=df,
                            thumbnail=tf,
                            connect_timeout=30.0,
                            read_timeout=120.0,
                            write_timeout=300.0,
                            pool_timeout=30.0,
                        )
                else:
                    return await bot.send_document(
                        chat_id=chat_id,
                        document=df,
                        connect_timeout=30.0,
                        read_timeout=120.0,
                        write_timeout=300.0,
                        pool_timeout=30.0,
                    )

        try:
            logger.info(
                "Sending video (%.1f MB) for job %s to chat_id=%s...",
                vid_file.stat().st_size / (1024 * 1024),
                job_id,
                chat_id,
            )
            sent_vid = await tg_retry(_send_video_once)
            if getattr(sent_vid, "message_id", None):
                delivered_msg_ids.append(int(sent_vid.message_id))
            video_sent = True
        except Exception as exc:
            last_err = exc
            logger.warning("send_video failed (%s); falling back to send_document.", exc)

        if not video_sent:
            try:
                sent_doc = await tg_retry(_send_document_once)
                if getattr(sent_doc, "message_id", None):
                    delivered_msg_ids.append(int(sent_doc.message_id))
                video_sent = True
            except Exception as exc2:
                last_err = exc2
                logger.error("send_document fallback also failed: %s", exc2)

        if not video_sent:
            await tg_retry(
                bot.send_message,
                chat_id=chat_id,
                text=(
                    f"Could not upload video to Telegram ({last_err}). "
                    "The rendered files are still saved locally in ready_to_post."
                ),
            )
    else:
        err_note = (
            telegram_skip_reason
            or "Video could not be sent over Telegram because it exceeded the size limit. Saved locally."
        )
        await tg_retry(bot.send_message, chat_id=chat_id, text=err_note)

    # MESSAGE 2: CAPTION alone (one tap copyable code block, HTML)
    caption_html = format_caption_only_html(short_caption)
    await tg_retry(
        bot.send_message,
        chat_id=chat_id,
        text=caption_html,
        parse_mode=ParseMode.HTML,
    )

    # MESSAGE 3: HASHTAGS alone (one tap copyable code block, HTML)
    hashtags_html = format_hashtags_only_html(hashtags_line)
    await tg_retry(
        bot.send_message,
        chat_id=chat_id,
        text=hashtags_html,
        parse_mode=ParseMode.HTML,
    )

    # MESSAGE 4: TIME FRAME (plain text + inline keyboard ONLY here)
    timeframe_text = format_timeframe_message(
        song=song,
        start_s=start_s,
        end_s=end_s,
        source=source,
        video_duration_s=video_duration_s,
        subtitles_status=subtitles_status,
        option_index=option_index,
        total_options=total_options,
        show_option_line=show_option_line,
    )
    sent_m4 = await tg_retry(
        bot.send_message,
        chat_id=chat_id,
        text=timeframe_text,
        reply_markup=build_result_keyboard(
            job_id,
            backdrop=backdrop,
            nohook=nohook,
            duration=duration,
            look=look,
        ),
    )
    if getattr(sent_m4, "message_id", None):
        delivered_msg_ids.append(int(sent_m4.message_id))
    logger.info("Delivered 4 messages for job %s to chat_id=%s.", job_id, chat_id)

    # Delete progress message (ignore errors)
    if progress_message_id is not None:
        try:
            await bot.delete_message(chat_id=chat_id, message_id=progress_message_id)
        except Exception:
            pass
    return delivered_msg_ids


class BotRuntime:
    """Holds shared bot configuration, queue, active job state, and persistence."""

    def __init__(
        self,
        config: ServerConfig,
        job_store: JobStore | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.allowed_ids = frozenset(int(uid) for uid in config.allowed_user_ids)
        self.job_store = job_store or JobStore()
        self.queue: asyncio.Queue[QueuedJob] = asyncio.Queue()
        self.queued_items: list[QueuedJob] = []
        self.active_job: QueuedJob | None = None
        self.pending_duplicates: dict[str, tuple[int, int, str, dict[str, Any]]] = {}
        self.pending_picks: dict[str, PendingPick] = {}
        self.pending_builds: dict[str, PendingBuild] = {}
        self.pending_images: dict[int, str] = {}
        self.pending_image_groups: dict[int, list[str]] = {}
        self.media_group_buffers: dict[str, dict[str, Any]] = {}
        self.pending_quote_builds: dict[int, str] = {}
        self.delivered_folders: dict[int, str] = {}
        self.history_refs: dict[str, ReadyFolderEntry] = {}
        self.pending_cleanups: dict[str, tuple[int, list[Path], float]] = {}
        self.start_time = time.monotonic()
        self.bot_username = ""
        self._worker_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def persist_config(self) -> bool:
        """Persist updated config to disk when ``config_path`` is set."""
        if self.config_path is None:
            return False
        save_server_config(self.config, self.config_path)
        return True

    def is_allowed(self, user_id: int | None) -> bool:
        return user_id is not None and int(user_id) in self.allowed_ids

    async def enqueue(self, item: QueuedJob) -> int:
        stored = StoredJob(
            job_id=item.job_id,
            chat_id=item.chat_id,
            user_id=item.user_id,
            url=item.url,
            video_id=item.video_id,
            overrides={k: v for k, v in item.overrides.items() if k != "candidates"},
            status="queued",
            candidates=list(item.overrides.get("candidates") or []),
            option_index=int(item.overrides.get("option", 1)),
            from_try_another=item.from_try_another,
        )
        self.job_store.upsert(stored)
        self.queued_items.append(item)
        await self.queue.put(item)
        return len(self.queued_items)

    def cancel_current(self) -> tuple[bool, int]:
        """Request cooperative cancellation on the active job and kill active subprocesses."""
        active = self.active_job
        had_active = active is not None
        if active is not None:
            active.cancel_event.set()
        killed = cancel_active_subprocesses()
        return had_active, killed

    async def worker_loop(self, app: Application[Any, Any, Any, Any, Any, Any]) -> None:
        self._loop = asyncio.get_running_loop()
        while True:
            item = await self.queue.get()
            try:
                if item in self.queued_items:
                    self.queued_items.remove(item)
                await self._process_one_job(app, item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unexpected error in bot worker loop: %s", redact_secrets(str(exc)))
            finally:
                self.active_job = None
                self.queue.task_done()

    async def _process_one_job(
        self,
        app: Application[Any, Any, Any, Any, Any, Any],
        item: QueuedJob,
    ) -> None:
        bot = app.bot
        self.active_job = item
        item.started_ts = time.monotonic()
        item.stage = "Reading video info"
        stored = self.job_store.get(item.job_id) or StoredJob(
            job_id=item.job_id,
            chat_id=item.chat_id,
            user_id=item.user_id,
            url=item.url,
            video_id=item.video_id,
            overrides={k: v for k, v in item.overrides.items() if k != "candidates"},
        )
        stored.status = "running"
        self.job_store.upsert(stored)
        logger.info("Starting job %s: %s (overrides=%s)", item.job_id, item.url, item.overrides)

        last_edit_ts = 0.0
        last_sent_text = ""
        progress_lock = threading.Lock()
        latest_state = {"stage": "Reading video info", "pct": 5}

        async def _push_progress(force: bool = False) -> None:
            nonlocal last_edit_ts, last_sent_text
            if item.progress_message_id is None:
                return
            now = time.monotonic()
            if not force and (now - last_edit_ts) < _PROGRESS_THROTTLE_S:
                return
            with progress_lock:
                stg = latest_state["stage"]
            elapsed = int(now - item.started_ts)
            title_part = f"\n{item.title}" if item.title else ""
            text = f"{stg}{title_part}\nElapsed: {elapsed}s"
            if text == last_sent_text:
                return
            last_edit_ts = now
            last_sent_text = text
            try:
                await bot.edit_message_text(
                    chat_id=item.chat_id,
                    message_id=item.progress_message_id,
                    text=text,
                )
            except TelegramError:
                pass

        await _push_progress(force=True)

        loop = asyncio.get_running_loop()

        def _thread_progress(stage: str, frac: float, _msg: str) -> None:
            pct = int(round(frac * 100))
            item.stage = stage
            item.percent = pct
            with progress_lock:
                latest_state["stage"] = stage
                latest_state["pct"] = pct
            loop.call_soon_threadsafe(lambda: asyncio.create_task(_push_progress(force=False)))

        try:
            ensure_min_disk_space(MIN_FREE_DISK_GB)
            run_ov = dict(item.overrides)
            run_ov["job_id"] = item.job_id
            run_ov["ready_to_post_dir"] = str(self.config.resolved_ready_to_post_dir())
            run_ov["telegram_target_mb"] = self.config.telegram_target_mb
            run_ov["max_video_duration_s"] = self.config.max_video_duration_s
            run_ov.setdefault("isolate_vocals", self.config.subtitles.isolate_vocals)
            run_ov.setdefault("min_confidence", self.config.subtitles.min_confidence)
            run_ov.setdefault("sub_style", self.config.subtitles.default_style)
            run_ov.setdefault("sub_pos", self.config.subtitles.default_pos)

            result: JobResult = await loop.run_in_executor(
                None,
                lambda: run_one_tap(
                    item.url,
                    overrides=run_ov,
                    progress_cb=_thread_progress,
                    cancel_event=item.cancel_event,
                ),
            )

            item.title = result.title
            stored.status = "completed"
            stored.completed_ts = time.time()
            stored.title = result.title
            stored.song = result.song
            stored.candidates = [c.to_dict() for c in result.candidates]
            stored.option_index = result.option_index
            stored.from_try_another = item.from_try_another
            stored.folder_path = str(result.folder_path) if result.folder_path else ""
            stored.reel_path = str(result.reel_path)
            stored.telegram_reel_path = str(result.telegram_reel_path) if result.telegram_reel_path else ""
            stored.cover_path = str(result.cover_path)
            stored.short_caption = result.short_caption
            stored.poetic_caption = result.poetic_caption
            stored.cta_caption = result.cta_caption
            stored.hashtags_line = result.hashtags_line
            stored.source_duration_s = result.source_duration_s
            stored.clip_duration_s = result.clip_duration_s
            stored.telegram_skip_reason = result.telegram_skip_reason
            stored.subtitles_requested = result.subtitles_requested
            stored.subtitles_status = result.subtitles_status
            stored.error = ""
            self.job_store.upsert(stored)

            if item.progress_message_id is not None:
                size_mb = (
                    result.telegram_size_bytes / (1024 * 1024)
                    if result.telegram_reel_path and result.telegram_size_bytes > 0
                    else 0.0
                )
                up_label = (
                    f"Uploading {size_mb:.1f} MB to Telegram..."
                    if size_mb > 0
                    else "Sending summary to Telegram..."
                )
                elapsed = int(time.monotonic() - item.started_ts)
                try:
                    await bot.edit_message_text(
                        chat_id=item.chat_id,
                        message_id=item.progress_message_id,
                        text=f"{up_label}\n{result.title}\nElapsed: {elapsed}s",
                    )
                except TelegramError:
                    pass

            delivered_ids = await deliver_reel_messages(
                bot=bot,
                chat_id=item.chat_id,
                job_id=item.job_id,
                telegram_reel_path=result.telegram_reel_path,
                cover_path=result.cover_path,
                short_caption=result.poetic_caption if len(result.poetic_caption.splitlines()) <= 3 else result.short_caption,
                hashtags_line=result.hashtags_line,
                song=result.song,
                start_s=result.chosen_window.start_s,
                end_s=result.chosen_window.end_s,
                source=result.chosen_window.source,
                video_duration_s=result.source_duration_s,
                clip_duration_s=result.clip_duration_s,
                subtitles_status=result.subtitles_status,
                option_index=result.option_index,
                total_options=max(1, len(result.candidates)),
                show_option_line=item.from_try_another,
                telegram_skip_reason=result.telegram_skip_reason,
                progress_message_id=item.progress_message_id,
                backdrop=str(item.overrides.get("backdrop", self.config.one_tap.backdrop)),
                nohook=bool(item.overrides.get("nohook", not self.config.one_tap.hook_text)),
                duration=int(round(result.clip_duration_s)),
                look=str(item.overrides.get("look", "Meherr Dark (Default)")),
                format_mode=result.format_mode,
            )
            for mid in (delivered_ids or []):
                self.delivered_folders[mid] = str(result.folder_path)
            if len(self.delivered_folders) > 60:
                for old_mid in list(self.delivered_folders.keys())[:-60]:
                    self.delivered_folders.pop(old_mid, None)

        except JobCancelledError:
            stored.status = "cancelled"
            stored.error = "Cancelled by user."
            stored.completed_ts = time.time()
            self.job_store.upsert(stored)
            if item.progress_message_id is not None:
                try:
                    await tg_retry(
                        bot.edit_message_text,
                        chat_id=item.chat_id,
                        message_id=item.progress_message_id,
                        text="Job cancelled and temp files cleaned.",
                    )
                except TelegramError:
                    pass
        except Exception as exc:
            err_msg = format_user_error(exc)
            logger.error("Job %s failed: %s", item.job_id, redact_secrets(str(exc)))
            stored.status = "failed"
            stored.error = err_msg
            stored.completed_ts = time.time()
            self.job_store.upsert(stored)
            if item.progress_message_id is not None:
                try:
                    await tg_retry(
                        bot.edit_message_text,
                        chat_id=item.chat_id,
                        message_id=item.progress_message_id,
                        text=err_msg,
                    )
                except TelegramError:
                    await tg_retry(bot.send_message, chat_id=item.chat_id, text=err_msg)
            else:
                await tg_retry(bot.send_message, chat_id=item.chat_id, text=err_msg)


def _format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h}:{m:02d}:{s:02d}"


def run_ytdlp_update() -> tuple[bool, str]:
    """Update yt-dlp inside the active Python environment and return ``(ok, version_or_msg)``."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "yt-dlp"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            shell=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "pip error").strip().splitlines()[-1]
            return False, err[:200]
        import yt_dlp  # noqa: PLC0415

        importlib.reload(yt_dlp)
        ver_mod = getattr(yt_dlp, "version", None)
        if ver_mod is not None:
            importlib.reload(ver_mod)
        ver = getattr(ver_mod, "__version__", "unknown")
        return True, str(ver)
    except Exception as exc:
        return False, str(exc)[:200]


def build_application(runtime: BotRuntime) -> Application[Any, Any, Any, Any, Any, Any]:
    """Build and configure the ``python-telegram-bot`` Application with handlers."""
    req = HTTPXRequest(
        connect_timeout=30.0,
        read_timeout=120.0,
        write_timeout=300.0,
        media_write_timeout=300.0,
        pool_timeout=30.0,
        httpx_kwargs={"limits": httpx.Limits(keepalive_expiry=15.0)},
    )
    poll_req = HTTPXRequest(
        connect_timeout=30.0,
        read_timeout=60.0,
        write_timeout=30.0,
        pool_timeout=30.0,
    )

    async def _post_init(app: Application[Any, Any, Any, Any, Any, Any]) -> None:
        me = await app.bot.get_me()
        runtime.bot_username = str(me.username or "bot")
        nvenc_str = "h264_nvenc" if detect_nvenc() else "libx264"
        logger.info(
            "Bot online | @%s | allowed_users=%d | encoder=%s",
            runtime.bot_username,
            len(runtime.allowed_ids),
            nvenc_str,
        )

        interrupted = runtime.job_store.restore_interrupted()
        runtime._worker_task = asyncio.create_task(runtime.worker_loop(app))
        try:
            loop = asyncio.get_running_loop()
            sub_ok, sub_msg = await loop.run_in_executor(None, run_subtitle_selftest)
            logger.info("Subtitle self-test: %s (%s)", "PASS" if sub_ok else "FAIL", sub_msg)
        except Exception as exc:
            logger.warning("Subtitle self-test failed: %s", exc)

        if runtime.config.notify_on_start:
            for uid in runtime.config.allowed_user_ids:
                try:
                    await tg_retry(
                        app.bot.send_message,
                        chat_id=uid,
                        text=f"Bot online (@{runtime.bot_username} · {nvenc_str}).",
                    )
                except Exception as exc:
                    logger.warning("Could not notify user %s on start: %s", uid, exc)

        for job in interrupted:
            try:
                kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Re-queue", callback_data=f"requeue:{job.job_id}")]]
                )
                await tg_retry(
                    app.bot.send_message,
                    chat_id=job.chat_id,
                    text=f"Previous job was interrupted by restart:\n{job.url}",
                    reply_markup=kb,
                )
            except Exception as exc:
                logger.warning("Failed notifying interrupted job %s: %s", job.job_id, exc)

    async def _post_shutdown(_app: Application[Any, Any, Any, Any, Any, Any]) -> None:
        runtime.cancel_current()
        if runtime._worker_task is not None and not runtime._worker_task.done():
            runtime._worker_task.cancel()
            try:
                await runtime._worker_task
            except asyncio.CancelledError:
                pass

    app = (
        ApplicationBuilder()
        .token(runtime.config.telegram_token)
        .request(req)
        .get_updates_request(poll_req)
        .post_init(_post_init)
        .post_shutdown(_post_shutdown)
        .build()
    )

    # Group -1: strict security allowlist gate before ANY handler
    async def allowlist_gate(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        uid = user.id if user is not None else None
        if not runtime.is_allowed(uid):
            logger.warning("Ignored unauthorized update from user_id=%s", uid)
            raise ApplicationHandlerStop

    async def cmd_start(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        await tg_retry(
            update.effective_message.reply_text,
            "Send any YouTube link to create a muted 1080x1920 30fps Reel.\n"
            "Example:\n"
            "https://youtu.be/VIDEO_ID 30s solid grain=18\n\n"
            "Use /pick <url> (or add 'pick' after any link) to preview top 5 timestamps first.\n"
            "Send /help for all overrides and commands.",
        )

    async def cmd_help(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        await tg_retry(
            update.effective_message.reply_text,
            "Overrides (optional, after the YouTube link):\n"
            "• 20s / 30s / 45s — clip duration\n"
            "• solid / blur — 16:9 backdrop\n"
            "• grain=NN — film grain 6–24\n"
            "• hook=Your text — custom opening hook (max 6 words)\n"
            "• nohook — disable hook text\n"
            "• loop — enable 0.5s loop crossfade\n"
            "• subs / subs! / nosubs — audio-transcribed subtitles (subs! forces low-confidence)\n"
            "• style=gold|pop|neon|minimal — subtitle look (default gold)\n"
            "• subpos=below|over · offset=+0.3/-0.3 · beat · notitle\n"
            "• Paste lyrics below link (Telugu line 1, optional English line 2, blank line between blocks) for exact alignment\n"
            "• pick / autopick — preview top 5 moments before rendering\n"
            "• start=MM:SS — manual start timestamp\n\n"
            "Commands:\n"
            "/pick /pickmode /fixsubs /build\n"
            "/history /cleanup /status /queue /cancel\n"
            "/last /captions /preset /targetmb /nvenc /updateytdlp /ping",
        )

    async def cmd_status(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        active = runtime.active_job
        q_len = len(runtime.queued_items)
        if active is None:
            msg = f"Idle. Queue length: {q_len}"
        else:
            elapsed = int(time.monotonic() - active.started_ts)
            msg = (
                f"Running: {active.title or active.url}\n"
                f"Stage: {active.stage} ({active.percent}%)\n"
                f"Elapsed: {elapsed}s\n"
                f"Queued behind: {q_len}"
            )
        await tg_retry(update.effective_message.reply_text, msg)

    async def cmd_queue(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        lines: list[str] = []
        if runtime.active_job is not None:
            lines.append(f"Active: {runtime.active_job.title or runtime.active_job.url} [{runtime.active_job.stage}]")
        for idx, qj in enumerate(runtime.queued_items, start=1):
            lines.append(f"{idx}. {qj.url}")
        text = "\n".join(lines) if lines else "Queue is empty."
        await tg_retry(update.effective_message.reply_text, text)

    async def cmd_cancel(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        had_active, killed = runtime.cancel_current()
        if had_active:
            await tg_retry(
                update.effective_message.reply_text,
                f"Cancellation requested (stopped {killed} active process(es)).",
            )
        else:
            await tg_retry(update.effective_message.reply_text, "No active job to cancel.")

    async def cmd_last(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None
        last = runtime.job_store.get_last_completed()
        if last is None:
            await tg_retry(update.effective_message.reply_text, "No completed reel found yet.")
            return
        cands = last.candidates or []
        idx = max(0, min(len(cands) - 1, last.option_index - 1)) if cands else 0
        win = cands[idx] if cands else {"start_s": 0.0, "end_s": last.clip_duration_s, "source": "Audio Energy Peak"}
        tg_path = Path(last.telegram_reel_path) if last.telegram_reel_path else None
        cov_path = Path(last.cover_path) if last.cover_path else None
        last_ov = last.overrides or {}
        last_backdrop = str(last_ov.get("backdrop", runtime.config.one_tap.backdrop))
        last_nohook = bool(last_ov.get("nohook", not runtime.config.one_tap.hook_text))
        last_duration = int(round(float(last_ov.get("duration", last.clip_duration_s or runtime.config.one_tap.duration))))
        last_look = str(last_ov.get("look", "Meherr Dark (Default)"))
        await deliver_reel_messages(
            bot=app.bot,
            chat_id=update.effective_chat.id,
            job_id=last.job_id,
            telegram_reel_path=tg_path,
            cover_path=cov_path,
            short_caption=last.poetic_caption if (last.poetic_caption and len(last.poetic_caption.splitlines()) <= 3) else last.short_caption,
            hashtags_line=last.hashtags_line,
            song=last.song or last.title,
            start_s=float(win.get("start_s", 0.0)),
            end_s=float(win.get("end_s", last.clip_duration_s)),
            source=str(win.get("source", "Audio Energy Peak")),
            video_duration_s=last.source_duration_s,
            clip_duration_s=last.clip_duration_s,
            subtitles_status=last.subtitles_status,
            option_index=last.option_index,
            total_options=max(1, len(cands)),
            show_option_line=last.from_try_another,
            telegram_skip_reason=last.telegram_skip_reason,
            backdrop=last_backdrop,
            nohook=last_nohook,
            duration=last_duration,
            look=last_look,
        )

    async def cmd_captions(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        last = runtime.job_store.get_last_completed()
        if last is None:
            await tg_retry(update.effective_message.reply_text, "No completed reel found yet.")
            return
        msg = (
            f"1) Short:\n{last.short_caption}\n\n"
            f"2) Poetic:\n{last.poetic_caption}\n\n"
            f"3) CTA:\n{last.cta_caption}\n\n"
            f"Hashtags:\n{last.hashtags_line}"
        )
        await tg_retry(update.effective_message.reply_text, msg[:4000])

    async def cmd_preset(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        p = load_filter_preset()
        ot = runtime.config.one_tap
        msg = (
            f"Signature Filter: {p.get('active_look')}\n"
            f"• Backdrop: {ot.backdrop} | Grain: {ot.grain}\n"
            f"• Brightness: {p.get('brightness')} | Contrast: {p.get('contrast')} | Saturation: {p.get('saturation')}\n"
            f"• Vignette: {p.get('vignette_angle')} | Unsharp: {p.get('unsharp_amount')}\n"
            f"• One-tap defaults: duration={ot.duration}s, hook={ot.hook_text}, loop={ot.loop}, "
            f"subs={ot.subtitles_default}, pick={ot.pick_before_render}\n"
            f"• Telegram target size: {runtime.config.telegram_target_mb:.0f} MB"
        )
        await tg_retry(update.effective_message.reply_text, msg)

    async def cmd_updateytdlp(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        status_msg = await tg_retry(update.effective_message.reply_text, "Updating yt-dlp...")
        loop = asyncio.get_running_loop()
        ok, detail = await loop.run_in_executor(None, run_ytdlp_update)
        if ok:
            await tg_retry(status_msg.edit_text, f"yt-dlp updated to version {detail}.")
        else:
            await tg_retry(status_msg.edit_text, f"yt-dlp update failed: {detail}")

    async def cmd_ping(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        uptime = _format_uptime(time.monotonic() - runtime.start_time)
        ok, reason, gpu_info = diagnose_nvenc()
        enc = "h264_nvenc" if ok else "libx264"
        gpu_part = f" [{gpu_info}]" if gpu_info else ""
        enc_line = f"{enc}{gpu_part}" if ok else f"{enc}{gpu_part} (NVENC inactive: {reason})"
        sub_ok, sub_msg = run_subtitle_selftest()
        sub_line = f"{'PASS' if sub_ok else 'FAIL'} ({sub_msg})"
        free_gb = check_free_disk_gb()
        await tg_retry(
            update.effective_message.reply_text,
            f"Pong! Uptime: {uptime}\nEncoder: {enc_line}\nSubtitles self-test: {sub_line}\n"
            f"Target upload: {runtime.config.telegram_target_mb:.0f} MB | Free disk: {free_gb:.1f} GB",
        )

    async def cmd_nvenc(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        ok, reason, gpu_info = diagnose_nvenc()
        enc = "h264_nvenc" if ok else "libx264"
        gpu_line = f"\nGPU: {gpu_info}" if gpu_info else ""
        if ok:
            msg = f"Hardware encoder active: {enc}{gpu_line}\nStatus: {reason}"
        else:
            msg = (
                f"Active encoder: {enc} (CPU fallback){gpu_line}\n"
                f"Reason: {reason}\n"
                "Tip: Updating the NVIDIA GPU driver to a current Game Ready / Studio release enables fast RTX hardware encoding."
            )
        await tg_retry(update.effective_message.reply_text, msg)

    async def cmd_targetmb(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        args = list(ctx.args or [])
        if not args:
            await tg_retry(
                update.effective_message.reply_text,
                f"Current Telegram target size: {runtime.config.telegram_target_mb:.0f} MB\n"
                "Usage: /targetmb <10-49> (for example: /targetmb 30 for faster phone uploads).",
            )
            return
        try:
            new_val = float(args[0])
        except ValueError:
            await tg_retry(update.effective_message.reply_text, "Usage: /targetmb <10-49>")
            return
        if new_val < 10.0 or new_val > 49.0:
            await tg_retry(update.effective_message.reply_text, "Please enter a size between 10 and 49 MB.")
            return
        runtime.config.telegram_target_mb = round(new_val, 1)
        saved = runtime.persist_config()
        suffix = " (saved to server.json)" if saved else ""
        await tg_retry(
            update.effective_message.reply_text,
            f"Telegram upload target set to {runtime.config.telegram_target_mb:.1f} MB{suffix}.",
        )

    async def cmd_pickmode(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        args = [a.strip().lower() for a in (ctx.args or []) if a.strip()]
        if args and args[0] in ("on", "true", "yes", "1"):
            runtime.config.one_tap.pick_before_render = True
        elif args and args[0] in ("off", "false", "no", "0"):
            runtime.config.one_tap.pick_before_render = False
        else:
            runtime.config.one_tap.pick_before_render = not runtime.config.one_tap.pick_before_render
        saved = runtime.persist_config()
        state = "ON (preview top 5 timestamps before rendering)" if runtime.config.one_tap.pick_before_render else "OFF (instant one-tap render)"
        suffix = " [saved]" if saved else ""
        await tg_retry(update.effective_message.reply_text, f"Candidate picker mode is now {state}{suffix}.")

    async def _submit_job(
        chat_id: int,
        user_id: int,
        url: str,
        overrides: dict[str, Any],
        force: bool = False,
        from_try_another: bool = False,
        reply_to: Any = None,
    ) -> None:
        try:
            ensure_min_disk_space(MIN_FREE_DISK_GB)
        except DiskSpaceError as exc:
            if reply_to is not None:
                await tg_retry(reply_to.reply_text, str(exc))
            else:
                await tg_retry(app.bot.send_message, chat_id=chat_id, text=str(exc))
            return

        vid_id = extract_youtube_video_id(url) or ""
        if not force:
            dup = runtime.job_store.find_recent_duplicate(url, vid_id)
            if dup is not None:
                dup_token = uuid.uuid4().hex[:10]
                runtime.pending_duplicates[dup_token] = (chat_id, user_id, url, dict(overrides))
                kb = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Render again", callback_data=f"dup:{dup_token}")]]
                )
                msg_txt = "This YouTube link was already processed or queued within the last hour."
                if reply_to is not None:
                    await tg_retry(reply_to.reply_text, msg_txt, reply_markup=kb)
                else:
                    await tg_retry(app.bot.send_message, chat_id=chat_id, text=msg_txt, reply_markup=kb)
                return

        pos = len(runtime.queued_items) + (1 if runtime.active_job else 0) + 1
        q_text = "Queued..." if pos == 1 else f"Queued (position {pos})..."
        if reply_to is not None:
            prog_msg = await tg_retry(reply_to.reply_text, q_text)
        else:
            prog_msg = await tg_retry(app.bot.send_message, chat_id=chat_id, text=q_text)

        item = QueuedJob(
            job_id=uuid.uuid4().hex[:10],
            chat_id=chat_id,
            user_id=user_id,
            url=url,
            video_id=vid_id,
            overrides=overrides,
            progress_message_id=prog_msg.message_id,
            from_try_another=from_try_another,
        )
        await runtime.enqueue(item)

    async def _start_picker_flow(
        chat_id: int,
        user_id: int,
        url: str,
        overrides: dict[str, Any],
        reply_to: Any = None,
    ) -> None:
        try:
            ensure_min_disk_space(MIN_FREE_DISK_GB)
        except DiskSpaceError as exc:
            if reply_to is not None:
                await tg_retry(reply_to.reply_text, str(exc))
            else:
                await tg_retry(app.bot.send_message, chat_id=chat_id, text=str(exc))
            return

        status_txt = "Scanning video & finding top 5 moments..."
        if reply_to is not None:
            status_msg = await tg_retry(reply_to.reply_text, status_txt)
        else:
            status_msg = await tg_retry(app.bot.send_message, chat_id=chat_id, text=status_txt)

        clean_ov = dict(overrides)
        clean_ov["pick"] = False
        dur_s = float(clean_ov.get("duration", runtime.config.one_tap.duration))
        loop = asyncio.get_running_loop()
        try:
            title, song, vid_dur, cands = await loop.run_in_executor(
                None,
                lambda: detect_top_candidates_for_picker(url, dur_s, runtime.config.max_video_duration_s),
            )
        except Exception as exc:
            err_msg = format_user_error(exc)
            logger.error("Candidate scan failed: %s", redact_secrets(str(exc)))
            await tg_retry(status_msg.edit_text, f"Could not scan moments:\n{err_msg}")
            return

        if not cands:
            await tg_retry(status_msg.edit_text, "No candidate moments detected; queuing auto-best render...")
            await _submit_job(chat_id=chat_id, user_id=user_id, url=url, overrides=clean_ov, force=True)
            return

        pick_id = uuid.uuid4().hex[:10]
        runtime.pending_picks[pick_id] = PendingPick(
            pick_id=pick_id,
            chat_id=chat_id,
            user_id=user_id,
            url=url,
            title=title,
            song=song,
            video_duration_s=vid_dur,
            overrides=clean_ov,
            candidates=cands,
            message_id=status_msg.message_id,
        )
        while len(runtime.pending_picks) > 25:
            runtime.pending_picks.pop(next(iter(runtime.pending_picks)))

        force_hours = vid_dur > 3600.0
        lines = [f"Pick a {int(round(dur_s))}s moment for:\n{song}", ""]
        option_btns: list[InlineKeyboardButton] = []
        for idx, cand in enumerate(cands[:5], start=1):
            st = format_clip_clock(float(cand.get("start_s", 0.0)), force_hours=force_hours)
            en = format_clip_clock(float(cand.get("end_s", dur_s)), force_hours=force_hours)
            src = str(cand.get("source") or "Moment")
            lines.append(f"{idx}. {st} – {en} ({src})")
            option_btns.append(InlineKeyboardButton(f"{idx}. {st}", callback_data=f"pick:{pick_id}:{idx}"))

        kb_rows: list[list[InlineKeyboardButton]] = []
        if option_btns[:3]:
            kb_rows.append(option_btns[:3])
        tail_row = option_btns[3:]
        tail_row.append(InlineKeyboardButton("Cancel", callback_data=f"pick:{pick_id}:cancel"))
        kb_rows.append(tail_row)

        await tg_retry(
            status_msg.edit_text,
            "\n".join(lines),
            reply_markup=InlineKeyboardMarkup(kb_rows),
        )

    async def cmd_pick(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None
        assert user is not None

        raw_text = update.effective_message.text or ""
        stripped = re.sub(r"^/pick(?:@[A-Za-z0-9_]+)?\s*", "", raw_text, count=1).strip()
        url, remaining, lyrics_text = extract_url_and_lyrics(stripped)
        if not url:
            await tg_retry(
                update.effective_message.reply_text,
                "Usage: /pick <youtube-url> [20s|30s|45s] [subs] [solid|blur]",
            )
            return
        overrides = parse_overrides(remaining)
        if lyrics_text:
            overrides["lyrics_text"] = lyrics_text
            overrides["subs"] = True
        overrides["pick"] = True
        await _start_picker_flow(
            chat_id=update.effective_chat.id,
            user_id=user.id,
            url=url,
            overrides=overrides,
            reply_to=update.effective_message,
        )

    async def _resend_ready_entry(chat_id: int, entry: ReadyFolderEntry) -> None:
        info = entry.info or {}
        stored_id = str(info.get("job_id") or "")
        stored_job = runtime.job_store.get(stored_id) if stored_id else None
        win = info.get("chosen_window") or {}
        cands = info.get("candidates") or []
        durs = info.get("durations") or {}
        subs_info = info.get("subtitles") or {}
        preset_info = info.get("preset") or {}
        parsed_cap, parsed_tags = parse_caption_txt(entry.caption_text)

        tg_file = entry.folder_path / "reel_telegram.mp4"
        reel_file = entry.folder_path / "reel.mp4"
        vid_to_send: Path | None = (
            tg_file
            if tg_file.is_file()
            else (reel_file if (reel_file.is_file() and reel_file.stat().st_size <= 49 * 1024 * 1024) else None)
        )
        cov_file = entry.folder_path / "cover.jpg"

        if stored_job is not None:
            caption = (
                stored_job.poetic_caption
                if (stored_job.poetic_caption and len(stored_job.poetic_caption.splitlines()) <= 3)
                else (stored_job.short_caption or parsed_cap)
            )
            hashtags = stored_job.hashtags_line or parsed_tags
            cb_id = stored_job.job_id
            ov = stored_job.overrides or {}
            backdrop = str(ov.get("backdrop", preset_info.get("backdrop", runtime.config.one_tap.backdrop)))
            nohook = bool(ov.get("nohook", not preset_info.get("hook_enabled", True)))
            clip_dur = float(durs.get("clip_s", stored_job.clip_duration_s or 30.0))
            vid_dur = float(durs.get("source_s", stored_job.source_duration_s or clip_dur))
            look = str(ov.get("look", preset_info.get("active_look", "Meherr Dark (Default)")))
            subs_status = str(subs_info.get("status", stored_job.subtitles_status or "off"))
            opt_idx = int(info.get("option_index", stored_job.option_index or 1))
            total_opts = max(1, len(cands) or len(stored_job.candidates or []))
            skip_reason = stored_job.telegram_skip_reason
        else:
            caption = parsed_cap
            hashtags = parsed_tags
            cb_id = stored_id or entry.ref_id
            ov = info.get("overrides") or {}
            backdrop = str(preset_info.get("backdrop", ov.get("backdrop", runtime.config.one_tap.backdrop)))
            nohook = not bool(preset_info.get("hook_enabled", not ov.get("nohook", False)))
            clip_dur = float(durs.get("clip_s", ov.get("duration", 30.0)))
            vid_dur = float(durs.get("source_s", clip_dur))
            look = str(preset_info.get("active_look", ov.get("look", "Meherr Dark (Default)")))
            subs_status = str(subs_info.get("status", "off"))
            opt_idx = int(info.get("option_index", 1))
            total_opts = max(1, len(cands))
            skip_reason = "" if vid_to_send is not None else "Local reel exceeds Telegram 50 MB upload cap; saved on PC."

        await deliver_reel_messages(
            bot=app.bot,
            chat_id=chat_id,
            job_id=cb_id,
            telegram_reel_path=vid_to_send,
            cover_path=cov_file if cov_file.is_file() else None,
            short_caption=caption,
            hashtags_line=hashtags,
            song=entry.song or entry.title,
            start_s=float(win.get("start_s", 0.0)),
            end_s=float(win.get("end_s", clip_dur)),
            source=str(win.get("source", "Audio Energy Peak")),
            video_duration_s=vid_dur,
            clip_duration_s=clip_dur,
            subtitles_status=subs_status,
            option_index=opt_idx,
            total_options=total_opts,
            show_option_line=False,
            telegram_skip_reason=skip_reason,
            backdrop=backdrop,
            nohook=nohook,
            duration=int(round(clip_dur)),
            look=look,
        )

    async def cmd_history(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not runtime.is_allowed(update.effective_user.id if update.effective_user else None):
            return
        assert update.effective_message is not None
        entries = scan_ready_to_post_folders(runtime.config.resolved_ready_to_post_dir(), limit=6)
        if not entries:
            await tg_retry(update.effective_message.reply_text, "No rendered reels found in ready_to_post yet.")
            return

        lines = ["Recent reels in ready_to_post:", ""]
        kb_rows: list[list[InlineKeyboardButton]] = []
        for idx, ent in enumerate(entries, start=1):
            runtime.history_refs[ent.ref_id] = ent
            while len(runtime.history_refs) > 60:
                runtime.history_refs.pop(next(iter(runtime.history_refs)))
            lines.append(
                f"{idx}. {ent.song} ({ent.created_at}) — "
                f"TG {ent.tg_mb:.1f} MB | Full {ent.reel_mb:.1f} MB"
            )
            kb_rows.append(
                [
                    InlineKeyboardButton(f"Send #{idx}", callback_data=f"hist:send:{ent.ref_id}"),
                    InlineKeyboardButton(f"Del #{idx}", callback_data=f"hist:del:{ent.ref_id}"),
                ]
            )
        await tg_retry(
            update.effective_message.reply_text,
            "\n".join(lines)[:4000],
            reply_markup=InlineKeyboardMarkup(kb_rows),
        )

    async def cmd_cleanup(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert user is not None

        args = [a.strip().lower() for a in (ctx.args or []) if a.strip()]
        days: int | None = 7
        if args:
            if args[0] == "all":
                days = None
            else:
                try:
                    days = int(args[0])
                except ValueError:
                    await tg_retry(update.effective_message.reply_text, "Usage: /cleanup [days|all] (default: 7 days)")
                    return
                if days < 0:
                    await tg_retry(update.effective_message.reply_text, "Days must be 0 or higher, or 'all'.")
                    return

        ready_root = runtime.config.resolved_ready_to_post_dir()
        if not ready_root.exists():
            await tg_retry(update.effective_message.reply_text, "ready_to_post folder does not exist yet.")
            return

        cutoff_ts = time.time() - (days * 86400.0) if days is not None else None
        targets: list[Path] = []
        total_bytes = 0
        for folder in sorted(ready_root.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            if cutoff_ts is not None and folder.stat().st_mtime >= cutoff_ts:
                continue
            targets.append(folder)
            total_bytes += sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())

        if not targets:
            scope = "any folders" if days is None else f"folders older than {days} day(s)"
            await tg_retry(update.effective_message.reply_text, f"No {scope} found to clean up.")
            return

        total_mb = total_bytes / (1024 * 1024)
        token = uuid.uuid4().hex[:10]
        runtime.pending_cleanups[token] = (user.id, targets, total_mb)
        while len(runtime.pending_cleanups) > 20:
            runtime.pending_cleanups.pop(next(iter(runtime.pending_cleanups)))

        scope_desc = "ALL folders" if days is None else f"folders older than {days} day(s)"
        kb = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(f"Confirm Delete ({len(targets)})", callback_data=f"cleanup:confirm:{token}"),
                    InlineKeyboardButton("Cancel", callback_data=f"cleanup:cancel:{token}"),
                ]
            ]
        )
        await tg_retry(
            update.effective_message.reply_text,
            f"Cleanup preview ({scope_desc}):\n"
            f"• {len(targets)} folder(s) in ready_to_post\n"
            f"• Total disk space to free: {total_mb:.1f} MB",
            reply_markup=kb,
        )

    async def _open_build_card(
        *,
        chat_id: int,
        user_id: int,
        query_or_url: str,
        overrides: dict[str, Any],
        image_path: str = "",
        image_paths: list[str] | None = None,
        reply_to: Any = None,
    ) -> None:
        ov = dict(overrides)
        img_list = list(image_paths or ([] if not image_path else [image_path]))
        if img_list:
            ov["image_path"] = img_list[0]
            if len(img_list) > 1:
                ov["image_paths"] = img_list
            ov.setdefault("subs", True)
            ov.setdefault("sub_pos", "float")
        pb = PendingBuild(
            build_id=uuid.uuid4().hex[:8],
            chat_id=chat_id,
            user_id=user_id,
            query_or_url=query_or_url,
            overrides=ov,
            image_path=img_list[0] if img_list else "",
            image_paths=img_list,
        )
        runtime.pending_builds[pb.build_id] = pb
        card_text, card_kb = _format_build_card(pb)
        if reply_to is not None:
            await tg_retry(reply_to.reply_text, card_text, reply_markup=card_kb)
        else:
            await tg_retry(app.bot.send_message, chat_id=chat_id, text=card_text, reply_markup=card_kb)

    async def cmd_build(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None
        assert user is not None

        raw_args = " ".join(ctx.args or []).strip()
        if not raw_args:
            await tg_retry(
                update.effective_message.reply_text,
                "Usage: /build <YouTube link or song name>\nOr just upload 1-6 photos with the song name as caption!",
            )
            return
        url, rem, lyrics_text = extract_url_and_lyrics(raw_args)
        ov = parse_overrides(rem if url else "")
        if lyrics_text:
            ov["lyrics_text"] = lyrics_text
            ov["subs"] = True
        pending_imgs = runtime.pending_image_groups.pop(user.id, [])
        pending_img = runtime.pending_images.pop(user.id, "")
        if not pending_imgs and pending_img:
            pending_imgs = [pending_img]
        await _open_build_card(
            chat_id=update.effective_chat.id,
            user_id=user.id,
            query_or_url=url or raw_args,
            overrides=ov,
            image_path=pending_imgs[0] if pending_imgs else "",
            image_paths=pending_imgs,
            reply_to=update.effective_message,
        )

    async def cmd_fixsubs(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None

        msg = update.effective_message
        raw_text = (msg.text or "").strip()
        # Strip leading /fixsubs[@bot] command token
        body = re.sub(r"^/fixsubs(?:@\S+)?\s*", "", raw_text, count=1, flags=re.IGNORECASE).strip()
        first_line, *rest_lines = body.splitlines()
        ov = parse_overrides(first_line)
        # If first line had no recognized overrides and there are no extra lines, treat whole body as lyrics
        if rest_lines:
            lyrics_text = "\n".join(rest_lines).strip() if ov else body
        else:
            lyrics_text = "" if ov else body

        if not lyrics_text and not ov:
            await tg_retry(
                msg.reply_text,
                "Reply to a rendered video (or use on your latest clip) with:\n"
                "/fixsubs style=pop offset=+0.2\n"
                "<optional corrected lyric lines>",
            )
            return

        target_folder: Path | None = None
        if msg.reply_to_message is not None:
            mapped = runtime.delivered_folders.get(int(msg.reply_to_message.message_id))
            if mapped and Path(mapped).is_dir():
                target_folder = Path(mapped)
        if target_folder is None:
            last = runtime.job_store.get_last_completed()
            if last and last.folder_path and Path(last.folder_path).is_dir():
                target_folder = Path(last.folder_path)
        if target_folder is None:
            await tg_retry(msg.reply_text, "No rendered reel folder found to fix subtitles on.")
            return

        progress_msg = await tg_retry(msg.reply_text, "Re-burning corrected subtitles (~5s)...")
        try:
            from core.pipeline import reburn_subtitles_fast

            fixed = await asyncio.to_thread(
                reburn_subtitles_fast,
                target_folder,
                lyrics_text,
                style=ov.get("sub_style"),
                subpos=ov.get("sub_pos"),
                offset_s=ov.get("sub_offset"),
                telegram_target_mb=float(runtime.config.telegram_target_mb),
            )
            if fixed.telegram_reel_path and Path(fixed.telegram_reel_path).is_file():
                fmt_spec = get_format_spec(fixed.format_mode)
                with open(fixed.telegram_reel_path, "rb") as vf:
                    sent_v = await tg_retry(
                        app.bot.send_video,
                        chat_id=update.effective_chat.id,
                        video=vf,
                        supports_streaming=True,
                        width=int(fmt_spec["width"]),
                        height=int(fmt_spec["height"]),
                        duration=max(1, int(round(fixed.clip_duration_s))),
                        caption=f"✅ Subtitles updated ({fixed.subtitles_status})",
                        connect_timeout=30.0,
                        read_timeout=120.0,
                        write_timeout=300.0,
                        pool_timeout=30.0,
                    )
                if getattr(sent_v, "message_id", None):
                    runtime.delivered_folders[int(sent_v.message_id)] = str(fixed.folder_path)
            else:
                await tg_retry(
                    app.bot.send_message,
                    chat_id=update.effective_chat.id,
                    text=f"✅ Subtitles updated locally in {fixed.folder_path.name} ({fixed.subtitles_status}).",
                )
        except Exception as exc:
            await tg_retry(
                app.bot.send_message,
                chat_id=update.effective_chat.id,
                text=f"Could not fix subtitles: {format_user_error(exc)}",
            )
        finally:
            try:
                await app.bot.delete_message(chat_id=update.effective_chat.id, message_id=progress_msg.message_id)
            except Exception:
                pass

    async def _finalize_media_group(mg_id: str) -> None:
        await asyncio.sleep(0.85)
        buf = runtime.media_group_buffers.pop(mg_id, None)
        if not buf:
            return
        imgs: list[str] = list(buf.get("images") or [])[:6]
        caption = str(buf.get("caption") or "").strip()
        user_id = int(buf["user_id"])
        chat_id = int(buf["chat_id"])
        first_msg = buf.get("first_msg")
        if not imgs:
            return
        if not caption:
            runtime.pending_image_groups[user_id] = imgs
            runtime.pending_images[user_id] = imgs[0]
            await tg_retry(
                first_msg.reply_text if first_msg is not None else app.bot.send_message,
                *([] if first_msg is not None else []),
                text=f"Saved {len(imgs)} photos! Now reply with the song name (e.g. Chuttamalle) or a YouTube link — they'll crossfade on the beat."
                if first_msg is None
                else f"Saved {len(imgs)} photos! Now reply with the song name (e.g. Chuttamalle) or a YouTube link — they'll crossfade on the beat.",
                **({"chat_id": chat_id} if first_msg is None else {}),
            )
            return
        url, rem, lyrics_text = extract_url_and_lyrics(caption)
        ov = parse_overrides(rem if url else "")
        if lyrics_text:
            ov["lyrics_text"] = lyrics_text
            ov["subs"] = True
        await _open_build_card(
            chat_id=chat_id,
            user_id=user_id,
            query_or_url=url or caption,
            overrides=ov,
            image_path=imgs[0],
            image_paths=imgs,
            reply_to=first_msg,
        )

    async def handle_photo_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None
        assert user is not None

        msg = update.effective_message
        uploads_dir = TMP_ROOT / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_img = uploads_dir / f"tg_{user.id}_{uuid.uuid4().hex[:8]}.jpg"

        if msg.photo:
            tg_file = await msg.photo[-1].get_file()
        elif msg.document is not None:
            tg_file = await msg.document.get_file()
        else:
            return
        await tg_file.download_to_drive(custom_path=str(dest_img))

        caption = (msg.caption or "").strip()
        mg_id = str(getattr(msg, "media_group_id", "") or "").strip()
        if mg_id:
            buf = runtime.media_group_buffers.get(mg_id)
            if buf is None:
                buf = {
                    "user_id": user.id,
                    "chat_id": update.effective_chat.id,
                    "images": [],
                    "caption": caption,
                    "first_msg": msg,
                    "task": None,
                }
                runtime.media_group_buffers[mg_id] = buf
            buf["images"].append(str(dest_img))
            if caption and not buf["caption"]:
                buf["caption"] = caption
            old_task = buf.get("task")
            if old_task is not None and not old_task.done():
                old_task.cancel()
            buf["task"] = asyncio.create_task(_finalize_media_group(mg_id))
            return

        if not caption:
            runtime.pending_image_groups.pop(user.id, None)
            runtime.pending_images[user.id] = str(dest_img)
            await tg_retry(
                msg.reply_text,
                "Photo saved! Now reply with the song name (e.g. Chuttamalle) or a YouTube link "
                "— you'll get tap buttons next.",
            )
            return

        url, rem, lyrics_text = extract_url_and_lyrics(caption)
        ov = parse_overrides(rem if url else "")
        if lyrics_text:
            ov["lyrics_text"] = lyrics_text
            ov["subs"] = True
        await _open_build_card(
            chat_id=update.effective_chat.id,
            user_id=user.id,
            query_or_url=url or caption,
            overrides=ov,
            image_path=str(dest_img),
            image_paths=[str(dest_img)],
            reply_to=msg,
        )

    async def handle_text_message(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not runtime.is_allowed(user.id if user else None):
            return
        assert update.effective_message is not None
        assert update.effective_chat is not None
        assert user is not None

        raw_text = update.effective_message.text or ""
        pending_qid = runtime.pending_quote_builds.pop(user.id, "")
        if pending_qid and pending_qid in runtime.pending_builds:
            pb = runtime.pending_builds[pending_qid]
            pb.overrides["quote_text"] = raw_text.strip()
            pb.overrides["subs"] = False
            card_text, card_kb = _format_build_card(pb)
            await tg_retry(update.effective_message.reply_text, card_text, reply_markup=card_kb)
            return

        url, remaining, lyrics_text = extract_url_and_lyrics(raw_text)
        pending_imgs = runtime.pending_image_groups.pop(user.id, [])
        pending_img = runtime.pending_images.pop(user.id, "")
        if not pending_imgs and pending_img:
            pending_imgs = [pending_img]
        if not url:
            song_query = raw_text.strip()
            if pending_imgs or song_query:
                await _open_build_card(
                    chat_id=update.effective_chat.id,
                    user_id=user.id,
                    query_or_url=song_query,
                    overrides={},
                    image_path=pending_imgs[0] if pending_imgs else "",
                    image_paths=pending_imgs,
                    reply_to=update.effective_message,
                )
                return
            await tg_retry(
                update.effective_message.reply_text,
                "Send a YouTube link, a song name, or upload a photo!",
            )
            return

        overrides = parse_overrides(remaining)
        if lyrics_text:
            overrides["lyrics_text"] = lyrics_text
            overrides["subs"] = True
        if pending_imgs:
            await _open_build_card(
                chat_id=update.effective_chat.id,
                user_id=user.id,
                query_or_url=url,
                overrides=overrides,
                image_path=pending_imgs[0],
                image_paths=pending_imgs,
                reply_to=update.effective_message,
            )
            return
        pick_choice = overrides.get("pick")
        should_pick = (
            pick_choice is True
            or (
                pick_choice is not False
                and runtime.config.one_tap.pick_before_render
                and "start" not in overrides
            )
        )
        if should_pick:
            await _start_picker_flow(
                chat_id=update.effective_chat.id,
                user_id=user.id,
                url=url,
                overrides=overrides,
                reply_to=update.effective_message,
            )
            return

        await _submit_job(
            chat_id=update.effective_chat.id,
            user_id=user.id,
            url=url,
            overrides=overrides,
            force=False,
            from_try_another=False,
            reply_to=update.effective_message,
        )

    async def _requeue_with_patch(
        *,
        job: StoredJob,
        chat_id: int,
        user_id: int,
        patch: dict[str, Any],
        answer_text: str,
        query: Any,
        from_try_another: bool | None = None,
        drop_candidates: bool = False,
        clear_keys: tuple[str, ...] = (),
    ) -> None:
        new_ov = dict(job.overrides)
        for key in clear_keys:
            new_ov.pop(key, None)
        new_ov.update(patch)
        if "subs" not in new_ov:
            new_ov["subs"] = job.subtitles_requested
        if drop_candidates:
            new_ov.pop("candidates", None)
            new_ov.pop("start", None)
            new_ov["option"] = 1
        else:
            if "option" not in patch:
                new_ov["option"] = job.option_index
            if job.candidates:
                new_ov["candidates"] = job.candidates
        await query.answer(answer_text)
        await _submit_job(
            chat_id=chat_id,
            user_id=user_id,
            url=job.url,
            overrides=new_ov,
            force=True,
            from_try_another=job.from_try_another if from_try_another is None else from_try_another,
        )

    async def handle_callback(update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        user = update.effective_user
        if query is None or not runtime.is_allowed(user.id if user else None):
            return
        assert user is not None

        data = str(query.data or "")
        m = _CALLBACK_RE.match(data)
        if not m:
            await query.answer("Unsupported action.", show_alert=False)
            return

        parts = [g for g in m.groups() if g is not None]
        action = parts[0]
        chat_id = query.message.chat_id if query.message else user.id

        if action == "dup":
            target_id = parts[1]
            pending = runtime.pending_duplicates.pop(target_id, None)
            if pending is None:
                await query.answer("Request expired. Please paste the link again.")
                return
            p_chat, p_user, p_url, p_ov = pending
            if p_user != user.id:
                runtime.pending_duplicates[target_id] = pending
                await query.answer("Not authorized.")
                return
            await query.answer("Re-queuing render...")
            await _submit_job(chat_id=p_chat, user_id=p_user, url=p_url, overrides=p_ov, force=True)
            return

        if action == "bld":
            build_id, sub_act = parts[1], parts[2]
            pb = runtime.pending_builds.get(build_id)
            if pb is None:
                await query.answer("Builder expired. Send the photo or /build again.")
                return
            if pb.user_id != user.id:
                await query.answer("Not authorized.")
                return
            if sub_act == "cancel":
                runtime.pending_builds.pop(build_id, None)
                await query.answer("Cancelled.")
                try:
                    await query.edit_message_text("Builder cancelled.")
                except Exception:
                    pass
                return
            if sub_act == "render":
                runtime.pending_builds.pop(build_id, None)
                await query.answer("Starting render...")
                try:
                    await query.edit_message_text(f"🚀 Queued: {pb.query_or_url}")
                except Exception:
                    pass
                await _submit_job(
                    chat_id=pb.chat_id,
                    user_id=pb.user_id,
                    url=pb.query_or_url,
                    overrides=dict(pb.overrides),
                    force=True,
                )
                return

            ov = pb.overrides
            if sub_act in ("fmt_reel", "fmt_post", "fmt_square"):
                ov["format_mode"] = sub_act[4:]
            elif sub_act in ("dur15", "dur30", "dur45"):
                ov["duration"] = int(sub_act[3:])
            elif sub_act.startswith("look_"):
                lkey = sub_act[5:]
                ov["look"] = _LOOK_KEY_TO_NAME.get(lkey, lkey)
            elif sub_act == "subs_off":
                ov["subs"] = False
                ov.pop("quote_text", None)
            elif sub_act == "subs_classic":
                ov["subs"] = True
                ov["sub_pos"] = "below"
                ov.pop("quote_text", None)
            elif sub_act == "subs_float":
                ov["subs"] = True
                ov["sub_pos"] = "float"
                ov.pop("quote_text", None)
            elif sub_act == "quote":
                runtime.pending_quote_builds[user.id] = build_id
                await query.answer("Send your quote text")
                await tg_retry(
                    app.bot.send_message,
                    chat_id=pb.chat_id,
                    text="💬 Reply with the quotation text to place on your image/video (subtitles will be turned OFF).",
                )
                return
            elif sub_act.startswith("tf_"):
                ov["text_format"] = sub_act[3:]
                ov["subs"] = True
                ov.pop("quote_text", None)
            elif sub_act == "bzoom":
                ov["beat_zoom"] = not bool(ov.get("beat_zoom", False))
            elif sub_act == "viz":
                ov["visualizer"] = not bool(ov.get("visualizer", False))
            elif sub_act == "czoom":
                ov["char_zoom"] = not bool(ov.get("char_zoom", False))
            elif sub_act == "slowmo":
                ov["slowmo"] = not bool(ov.get("slowmo", False))
            elif sub_act == "reverb":
                ov["reverb"] = not bool(ov.get("reverb", False))
            elif sub_act == "hook_auto":
                is_auto = str(ov.get("hook_text", "")).lower() in ("auto", "bait")
                if is_auto:
                    ov.pop("hook_text", None)
                else:
                    ov["hook_text"] = "auto"

            card_text, card_kb = _format_build_card(pb)
            await query.answer("Updated")
            try:
                await query.edit_message_text(card_text, reply_markup=card_kb)
            except BadRequest:
                pass
            return

        if action == "pick":
            pick_id, choice = parts[1], parts[2]
            pending_pick = runtime.pending_picks.pop(pick_id, None)
            if pending_pick is None:
                await query.answer("Selection expired. Send /pick again.")
                return
            if pending_pick.user_id != user.id:
                runtime.pending_picks[pick_id] = pending_pick
                await query.answer("Not authorized.")
                return
            if choice == "cancel":
                await query.answer("Cancelled.")
                try:
                    await query.edit_message_text("Selection cancelled.")
                except Exception:
                    pass
                return
            opt_idx = int(choice)
            total_c = max(1, len(pending_pick.candidates))
            opt_idx = min(opt_idx, total_c)
            new_ov = dict(pending_pick.overrides)
            new_ov.pop("start", None)
            new_ov["option"] = opt_idx
            new_ov["candidates"] = pending_pick.candidates
            await query.answer(f"Queued Option {opt_idx}...")
            try:
                await query.edit_message_text(f"Selected Option {opt_idx}/{total_c}: {pending_pick.song}")
            except Exception:
                pass
            await _submit_job(
                chat_id=pending_pick.chat_id,
                user_id=user.id,
                url=pending_pick.url,
                overrides=new_ov,
                force=True,
                from_try_another=(opt_idx > 1),
            )
            return

        if action == "hist":
            sub_act, ref_id = parts[1], parts[2]
            if sub_act == "cancel":
                await query.answer("Cancelled.")
                try:
                    await query.edit_message_text("Folder deletion cancelled.")
                except Exception:
                    pass
                return
            entry = runtime.history_refs.get(ref_id)
            if entry is None:
                await query.answer("History entry expired. Run /history again.")
                return
            if sub_act == "send":
                if not entry.folder_path.exists():
                    await query.answer("Folder no longer exists on disk.")
                    return
                await query.answer(f"Sending {entry.song[:30]}...")
                await _resend_ready_entry(chat_id, entry)
                return
            if sub_act == "del":
                await query.answer("Confirm deletion")
                mb = entry.total_bytes / (1024 * 1024)
                kb = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("Confirm Delete", callback_data=f"hist:delok:{ref_id}"),
                            InlineKeyboardButton("Cancel", callback_data=f"hist:cancel:{ref_id}"),
                        ]
                    ]
                )
                try:
                    await query.edit_message_text(
                        f"Delete rendered folder?\n{entry.folder_path.name} ({mb:.1f} MB)",
                        reply_markup=kb,
                    )
                except Exception:
                    pass
                return
            if sub_act == "delok":
                runtime.history_refs.pop(ref_id, None)
                freed_mb = entry.total_bytes / (1024 * 1024)
                if entry.folder_path.is_dir():
                    shutil.rmtree(entry.folder_path, ignore_errors=False)
                await query.answer("Folder deleted.")
                try:
                    await query.edit_message_text(f"Deleted {entry.folder_path.name} ({freed_mb:.1f} MB freed).")
                except Exception:
                    pass
                return

        if action == "cleanup":
            sub_act, token = parts[1], parts[2]
            pending_clean = runtime.pending_cleanups.pop(token, None)
            if pending_clean is None:
                await query.answer("Cleanup request expired. Run /cleanup again.")
                return
            c_user, target_paths, _est_mb = pending_clean
            if c_user != user.id:
                runtime.pending_cleanups[token] = pending_clean
                await query.answer("Not authorized.")
                return
            if sub_act == "cancel":
                await query.answer("Cleanup cancelled.")
                try:
                    await query.edit_message_text("Cleanup cancelled.")
                except Exception:
                    pass
                return
            removed = 0
            freed_bytes = 0
            for path in target_paths:
                if path.is_dir():
                    freed_bytes += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                    shutil.rmtree(path, ignore_errors=True)
                    removed += 1
            freed_mb = freed_bytes / (1024 * 1024)
            await query.answer(f"Removed {removed} folder(s).")
            try:
                await query.edit_message_text(
                    f"Cleanup complete: deleted {removed} folder(s), freed {freed_mb:.1f} MB."
                )
            except Exception:
                pass
            return

        target_id = parts[1]
        job = runtime.job_store.get(target_id)
        if job is None:
            await query.answer("Job data is no longer available.")
            return

        if action == "requeue":
            await query.answer("Re-queuing interrupted job...")
            await _submit_job(
                chat_id=chat_id,
                user_id=user.id,
                url=job.url,
                overrides=dict(job.overrides),
                force=True,
            )
            return

        if action == "next":
            cands = job.candidates or []
            total = max(1, len(cands))
            next_opt = (job.option_index % total) + 1
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"option": next_opt},
                answer_text=f"Rendering option {next_opt} of {total}...",
                query=query,
                from_try_another=True,
                clear_keys=("start",),
            )
            return

        if action in ("solid", "blur"):
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"backdrop": action},
                answer_text=f"Re-rendering with {action} backdrop...",
                query=query,
            )
            return

        if action == "grain":
            cur_grain = int(job.overrides.get("grain", runtime.config.one_tap.grain or GRAIN_DEFAULT))
            new_grain = min(GRAIN_MAX, cur_grain + 4)
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"grain": new_grain},
                answer_text=f"Re-rendering with grain={new_grain}...",
                query=query,
            )
            return

        if action in ("nohook", "hookon"):
            new_nohook = action == "nohook"
            label = "without hook" if new_nohook else "with hook"
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"nohook": new_nohook},
                answer_text=f"Re-rendering {label}...",
                query=query,
            )
            return

        if action == "dur":
            new_dur = int(parts[2])
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"duration": new_dur},
                answer_text=f"Finding best {new_dur}s window...",
                query=query,
                from_try_another=False,
                drop_candidates=True,
            )
            return

        if action == "look":
            look_key = parts[2]
            look_name = _LOOK_KEY_TO_NAME[look_key]
            short_lbl = _LOOK_SHORT_LABELS.get(look_name, look_name)
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"look": look_name},
                answer_text=f"Re-rendering with {short_lbl} look...",
                query=query,
            )
            return

        if action == "bzoom":
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"beat_zoom": not bool(job.overrides.get("beat_zoom", False))},
                answer_text="Toggling BeatZoom...",
                query=query,
            )
            return

        if action == "viz":
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"visualizer": not bool(job.overrides.get("visualizer", False))},
                answer_text="Toggling Visualizer...",
                query=query,
            )
            return

        if action == "float":
            await _requeue_with_patch(
                job=job,
                chat_id=chat_id,
                user_id=user.id,
                patch={"subs": True, "sub_pos": "float"},
                answer_text="Re-rendering with floating subtitles...",
                query=query,
            )
            return

    conflict_detected = False

    async def error_handler(_update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        nonlocal conflict_detected
        err = ctx.error
        if isinstance(err, Conflict):
            conflict_detected = True
            logger.error(
                "Telegram Conflict: another bot instance is already polling getUpdates. "
                "Stop the other instance and try again."
            )
            app.stop_running()
            return
        logger.error("Unhandled Telegram update error: %s", redact_secrets(str(err)))

    app._conflict_detected = lambda: conflict_detected  # type: ignore[attr-defined]

    app.add_handler(TypeHandler(Update, allowlist_gate), group=-1)
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CommandHandler("last", cmd_last))
    app.add_handler(CommandHandler("captions", cmd_captions))
    app.add_handler(CommandHandler("preset", cmd_preset))
    app.add_handler(CommandHandler("updateytdlp", cmd_updateytdlp))
    app.add_handler(CommandHandler("ping", cmd_ping))
    app.add_handler(CommandHandler("nvenc", cmd_nvenc))
    app.add_handler(CommandHandler("targetmb", cmd_targetmb))
    app.add_handler(CommandHandler("pick", cmd_pick))
    app.add_handler(CommandHandler("pickmode", cmd_pickmode))
    app.add_handler(CommandHandler("history", cmd_history))
    app.add_handler(CommandHandler("cleanup", cmd_cleanup))
    app.add_handler(CommandHandler("build", cmd_build))
    app.add_handler(CommandHandler("fixsubs", cmd_fixsubs))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo_message))
    app.add_error_handler(error_handler)
    return app


def main() -> int:
    """Entry point for ``python -m bot.telegram_bot``."""
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        config = load_server_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    configure_bot_logging(token=config.telegram_token)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    config.resolved_ready_to_post_dir().mkdir(parents=True, exist_ok=True)

    try:
        acquire_bot_lock()
    except BotLockError as exc:
        logger.error("%s", exc)
        return 1

    try:
        if config.auto_update_ytdlp:
            logger.info("Auto-updating yt-dlp on startup...")
            ok, info = run_ytdlp_update()
            logger.info("yt-dlp startup update: %s (%s)", "OK" if ok else "FAILED", info)

        runtime = BotRuntime(config, config_path=SERVER_CONFIG_PATH)
        app = build_application(runtime)
        app.run_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=False,
            bootstrap_retries=3,
            close_loop=False,
        )
        if getattr(app, "_conflict_detected", lambda: False)():
            return 1
        return 0
    except Conflict:
        logger.error(
            "Telegram Conflict: another bot instance is polling with this token. Stopping."
        )
        return 1
    except KeyboardInterrupt:
        logger.info("Bot stopped by user interrupt.")
        return 0
    except Exception as exc:
        logger.exception("Fatal bot error: %s", redact_secrets(str(exc)))
        return 1
    finally:
        release_bot_lock()


if __name__ == "__main__":
    raise SystemExit(main())
