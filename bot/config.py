"""Server configuration loading, validation, logging setup, and token redaction."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from config.constants import (
    DEFAULT_MAX_VIDEO_DURATION_S,
    GRAIN_DEFAULT,
    GRAIN_MAX,
    GRAIN_MIN,
    LOGS_DIR,
    PROJECT_ROOT,
    SERVER_CONFIG_PATH,
    SUBTITLE_MIN_CONFIDENCE_DEFAULT,
    SUBTITLE_POS_DEFAULT,
    SUBTITLE_STYLE_DEFAULT,
    SUBTITLE_STYLES,
    TELEGRAM_TARGET_MB_DEFAULT,
)

_TOKEN_FORMAT_RE = re.compile(r"^\d{6,}:[A-Za-z0-9_-]{20,}$")
_BOT_URL_RE = re.compile(r"(https?://api\.telegram\.org/bot)[^/\s\"']+", re.IGNORECASE)
_INLINE_TOKEN_RE = re.compile(r"\b(\d{6,15}):[A-Za-z0-9_-]{20,}\b")

_REGISTERED_TOKENS_LOCK = threading.Lock()
_REGISTERED_TOKENS: set[str] = set()


class ConfigError(ValueError):
    """Raised when config/server.json is missing or fails schema validation."""


def register_redacted_token(token: str) -> None:
    """Register a bot token so all log filters always scrub it."""
    tok = (token or "").strip()
    if tok:
        with _REGISTERED_TOKENS_LOCK:
            _REGISTERED_TOKENS.add(tok)


def redact_secrets(text: str, extra_tokens: tuple[str, ...] = ()) -> str:
    """Redact Telegram bot tokens from arbitrary log strings or URLs."""
    if not text:
        return text
    out = text
    with _REGISTERED_TOKENS_LOCK:
        tokens = list(_REGISTERED_TOKENS)
    for tok in (*tokens, *extra_tokens):
        if tok and tok in out:
            out = out.replace(tok, "<REDACTED_TOKEN>")
    out = _BOT_URL_RE.sub(r"\1<REDACTED>", out)
    out = _INLINE_TOKEN_RE.sub(r"\1:<REDACTED>", out)
    return out


class TokenRedactingFilter(logging.Filter):
    """Logging filter that strips bot tokens from messages, args, and tracebacks."""

    def __init__(self, token: str = "") -> None:
        super().__init__()
        if token:
            register_redacted_token(token)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        record.msg = redact_secrets(formatted)
        record.args = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


@dataclass(slots=True)
class OneTapDefaults:
    """Default rendering options for one-tap pipeline jobs."""

    duration: int = 30
    hook_text: bool = True
    loop: bool = False
    subtitles_default: bool = False
    backdrop: str = "blur"
    grain: int = GRAIN_DEFAULT
    pick_before_render: bool = False


@dataclass(slots=True)
class SubtitlesConfig:
    """Configuration for Whisper transcription and styling of optional subtitles."""

    isolate_vocals: bool = False
    min_confidence: int = SUBTITLE_MIN_CONFIDENCE_DEFAULT
    default_style: str = SUBTITLE_STYLE_DEFAULT
    default_pos: str = SUBTITLE_POS_DEFAULT


@dataclass(slots=True)
class ServerConfig:
    """Validated bot & pipeline configuration loaded from ``config/server.json``."""

    telegram_token: str
    allowed_user_ids: list[int]
    ready_to_post_dir: str = "ready_to_post"
    telegram_target_mb: float = TELEGRAM_TARGET_MB_DEFAULT
    notify_on_start: bool = True
    auto_update_ytdlp: bool = False
    one_tap: OneTapDefaults = field(default_factory=OneTapDefaults)
    subtitles: SubtitlesConfig = field(default_factory=SubtitlesConfig)
    max_video_duration_s: float = DEFAULT_MAX_VIDEO_DURATION_S

    def resolved_ready_to_post_dir(self, base_dir: Path = PROJECT_ROOT) -> Path:
        p = Path(self.ready_to_post_dir)
        return p if p.is_absolute() else (base_dir / p)

    def to_json_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "telegram_token": self.telegram_token,
            "allowed_user_ids": [int(uid) for uid in self.allowed_user_ids],
            "ready_to_post_dir": self.ready_to_post_dir,
            "telegram_target_mb": self.telegram_target_mb,
            "notify_on_start": bool(self.notify_on_start),
            "auto_update_ytdlp": bool(self.auto_update_ytdlp),
            "one_tap": asdict(self.one_tap),
            "subtitles": asdict(self.subtitles),
        }
        if self.max_video_duration_s != DEFAULT_MAX_VIDEO_DURATION_S:
            data["max_video_duration_s"] = self.max_video_duration_s
        return data


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigError(f"'{name}' must be a boolean (true/false).")
    return val


def validate_server_config(raw: Any) -> ServerConfig:
    """Validate raw parsed JSON dict against the ``config/server.json`` schema."""
    if not isinstance(raw, dict):
        raise ConfigError("Server config JSON root must be an object.")

    token = str(raw.get("telegram_token") or "").strip()
    if not token or token == "PASTE_YOUR_BOTFATHER_TOKEN_HERE":
        raise ConfigError("'telegram_token' is missing or still set to the example placeholder.")
    if not _TOKEN_FORMAT_RE.match(token):
        raise ConfigError(
            "'telegram_token' has invalid format (expected '<digits>:<secret>' from @BotFather)."
        )

    raw_ids = raw.get("allowed_user_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ConfigError("'allowed_user_ids' must be a non-empty list of integer Telegram user IDs.")
    allowed_ids: list[int] = []
    for item in raw_ids:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ConfigError(f"Invalid user ID in 'allowed_user_ids': {item!r} (must be positive int).")
        if item not in allowed_ids:
            allowed_ids.append(item)

    ready_dir = str(raw.get("ready_to_post_dir", "ready_to_post") or "").strip()
    if not ready_dir:
        raise ConfigError("'ready_to_post_dir' must be a non-empty directory path.")

    target_mb_raw = raw.get("telegram_target_mb", TELEGRAM_TARGET_MB_DEFAULT)
    if isinstance(target_mb_raw, bool) or not isinstance(target_mb_raw, (int, float)):
        raise ConfigError("'telegram_target_mb' must be a number.")
    target_mb = float(target_mb_raw)
    if target_mb <= 0 or target_mb > 50.0:
        raise ConfigError("'telegram_target_mb' must be > 0 and <= 50 MB.")

    notify_on_start = _require_bool(raw.get("notify_on_start", True), "notify_on_start")
    auto_update_ytdlp = _require_bool(raw.get("auto_update_ytdlp", False), "auto_update_ytdlp")

    max_vid_raw = raw.get("max_video_duration_s", DEFAULT_MAX_VIDEO_DURATION_S)
    if isinstance(max_vid_raw, bool) or not isinstance(max_vid_raw, (int, float)) or float(max_vid_raw) <= 30:
        raise ConfigError("'max_video_duration_s' must be a number > 30.")

    ot_raw = raw.get("one_tap", {})
    if ot_raw is None:
        ot_raw = {}
    if not isinstance(ot_raw, dict):
        raise ConfigError("'one_tap' must be an object.")

    dur_raw = ot_raw.get("duration", 30)
    if isinstance(dur_raw, bool) or not isinstance(dur_raw, int) or not (10 <= dur_raw <= 60):
        raise ConfigError("'one_tap.duration' must be an integer between 10 and 60.")

    hook_text = _require_bool(ot_raw.get("hook_text", True), "one_tap.hook_text")
    loop = _require_bool(ot_raw.get("loop", False), "one_tap.loop")
    sub_raw = ot_raw.get("subtitles_default", ot_raw.get("subtitles", False))
    subtitles_default = _require_bool(sub_raw, "one_tap.subtitles_default")
    pick_before_render = _require_bool(ot_raw.get("pick_before_render", False), "one_tap.pick_before_render")

    backdrop = str(ot_raw.get("backdrop", "blur")).lower().strip()
    if backdrop not in ("blur", "solid"):
        raise ConfigError("'one_tap.backdrop' must be 'blur' or 'solid'.")

    grain_raw = ot_raw.get("grain", GRAIN_DEFAULT)
    if isinstance(grain_raw, bool) or not isinstance(grain_raw, int) or not (GRAIN_MIN <= grain_raw <= GRAIN_MAX):
        raise ConfigError(f"'one_tap.grain' must be an integer between {GRAIN_MIN} and {GRAIN_MAX}.")

    sub_cfg_raw = raw.get("subtitles", {})
    if sub_cfg_raw is None:
        sub_cfg_raw = {}
    if not isinstance(sub_cfg_raw, dict):
        raise ConfigError("'subtitles' must be an object.")
    isolate_vocals = _require_bool(sub_cfg_raw.get("isolate_vocals", False), "subtitles.isolate_vocals")
    min_conf_raw = sub_cfg_raw.get("min_confidence", SUBTITLE_MIN_CONFIDENCE_DEFAULT)
    if isinstance(min_conf_raw, bool) or not isinstance(min_conf_raw, int) or not (0 <= min_conf_raw <= 100):
        raise ConfigError("'subtitles.min_confidence' must be an integer between 0 and 100.")
    sub_style_raw = str(sub_cfg_raw.get("default_style", SUBTITLE_STYLE_DEFAULT)).lower().strip()
    if sub_style_raw not in SUBTITLE_STYLES:
        raise ConfigError(f"'subtitles.default_style' must be one of {', '.join(SUBTITLE_STYLES)}.")
    sub_pos_raw = str(sub_cfg_raw.get("default_pos", SUBTITLE_POS_DEFAULT)).lower().strip()
    if sub_pos_raw not in ("below", "over"):
        raise ConfigError("'subtitles.default_pos' must be 'below' or 'over'.")

    register_redacted_token(token)
    return ServerConfig(
        telegram_token=token,
        allowed_user_ids=allowed_ids,
        ready_to_post_dir=ready_dir,
        telegram_target_mb=target_mb,
        notify_on_start=notify_on_start,
        auto_update_ytdlp=auto_update_ytdlp,
        one_tap=OneTapDefaults(
            duration=dur_raw,
            hook_text=hook_text,
            loop=loop,
            subtitles_default=subtitles_default,
            backdrop=backdrop,
            grain=grain_raw,
            pick_before_render=pick_before_render,
        ),
        subtitles=SubtitlesConfig(
            isolate_vocals=isolate_vocals,
            min_confidence=min_conf_raw,
            default_style=sub_style_raw,
            default_pos=sub_pos_raw,
        ),
        max_video_duration_s=float(max_vid_raw),
    )


def load_server_config(path: Path = SERVER_CONFIG_PATH) -> ServerConfig:
    """Load and validate ``config/server.json``."""
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}. Run 'python setup_bot.py' first.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to parse {path}: {exc}") from exc
    return validate_server_config(raw)


def save_server_config(config: ServerConfig, path: Path = SERVER_CONFIG_PATH) -> Path:
    """Validate and write ``config/server.json`` as pretty-printed UTF-8 JSON."""
    validated = validate_server_config(config.to_json_dict())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(validated.to_json_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def configure_bot_logging(
    log_file: Path = LOGS_DIR / "bot.log",
    level: int = logging.INFO,
    token: str = "",
) -> logging.Logger:
    """Configure rotating file + console logging with automatic token redaction."""
    if token:
        register_redacted_token(token)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    redactor = TokenRedactingFilter(token)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # Remove existing bot file/stream handlers on repeated init to prevent duplicate lines
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    file_handler.addFilter(redactor)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(fmt)
    stream_handler.addFilter(redactor)

    root.addHandler(file_handler)
    root.addHandler(stream_handler)

    # Silence noisy HTTP transport loggers that embed full request URLs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.INFO)
    return logging.getLogger("meherr_reel_studio.bot")
