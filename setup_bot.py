"""First-time interactive setup & user allowlist wizard for Meherr Reel Telegram Bot."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from bot.config import (
    ConfigError,
    OneTapDefaults,
    ServerConfig,
    load_server_config,
    redact_secrets,
    register_redacted_token,
    save_server_config,
)
from config.constants import (
    LOGS_DIR,
    READY_TO_POST_ROOT,
    SERVER_CONFIG_PATH,
    TMP_ROOT,
)
from core.ffmpeg_utils import detect_nvenc

TELEGRAM_API_BASE = "https://api.telegram.org"


@dataclass(slots=True)
class PrereqCheck:
    """One prerequisite check result for display and testing."""

    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str

    @property
    def ok(self) -> bool:
        return self.status in ("PASS", "WARN")


def check_internet_access(timeout_s: float = 8.0) -> tuple[bool, str]:
    """Verify HTTPS connectivity to api.telegram.org without needing a bot token."""
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(TELEGRAM_API_BASE)
        return True, f"Reachable (HTTP {resp.status_code})"
    except httpx.HTTPError as exc:
        return False, f"Cannot reach api.telegram.org: {exc.__class__.__name__}"


def check_prerequisites(
    internet_checker: Callable[[], tuple[bool, str]] | None = None,
    nvenc_detector: Callable[[], bool] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> list[PrereqCheck]:
    """Run all environment prerequisite checks and return structured PASS/WARN/FAIL items."""
    internet_fn = internet_checker or check_internet_access
    nvenc_fn = nvenc_detector or detect_nvenc
    which_lookup = which_fn or shutil.which
    checks: list[PrereqCheck] = []

    # 1. Python version >= 3.11
    vi = sys.version_info
    py_ver = f"{vi.major}.{vi.minor}.{vi.micro}"
    if (vi.major, vi.minor) >= (3, 11):
        checks.append(PrereqCheck("Python version", "PASS", f"Python {py_ver}"))
    else:
        checks.append(PrereqCheck("Python version", "FAIL", f"Python {py_ver} (requires 3.11+)"))

    # 2. FFmpeg + ffprobe on PATH
    ffmpeg_path = which_lookup("ffmpeg")
    ffprobe_path = which_lookup("ffprobe")
    if ffmpeg_path and ffprobe_path:
        checks.append(PrereqCheck("FFmpeg on PATH", "PASS", ffmpeg_path))
    else:
        missing = [n for n, p in (("ffmpeg", ffmpeg_path), ("ffprobe", ffprobe_path)) if not p]
        checks.append(
            PrereqCheck("FFmpeg on PATH", "FAIL", f"Missing {', '.join(missing)} on PATH")
        )

    # 3. h264_nvenc (warn only)
    try:
        nvenc_ok = bool(nvenc_fn())
    except Exception:
        nvenc_ok = False
    if nvenc_ok:
        checks.append(PrereqCheck("NVIDIA NVENC (h264_nvenc)", "PASS", "Hardware encoder ready"))
    else:
        checks.append(
            PrereqCheck(
                "NVIDIA NVENC (h264_nvenc)",
                "WARN",
                "Unavailable (will fall back to libx264 CPU encoding)",
            )
        )

    # 4. yt-dlp importable
    try:
        import yt_dlp  # noqa: PLC0415

        ver = getattr(getattr(yt_dlp, "version", None), "__version__", "installed")
        checks.append(PrereqCheck("yt-dlp package", "PASS", f"yt-dlp {ver}"))
    except ImportError as exc:
        checks.append(PrereqCheck("yt-dlp package", "FAIL", f"Not importable: {exc}"))

    # 5. Internet access
    net_ok, net_detail = internet_fn()
    checks.append(PrereqCheck("Internet access", "PASS" if net_ok else "FAIL", net_detail))

    return checks


def print_prereq_report(checks: list[PrereqCheck]) -> bool:
    """Print PASS/WARN/FAIL table and return True if no hard failures occurred."""
    print("\n=== Prerequisite Checks ===")
    all_ok = True
    for item in checks:
        print(f"  [{item.status:<4}] {item.name}: {item.detail}")
        if item.status == "FAIL":
            all_ok = False
    print("")
    return all_ok


def telegram_api_call(
    token: str,
    method: str,
    params: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Perform a synchronous Telegram Bot API call with token-safe error messages."""
    register_redacted_token(token)
    url = f"{TELEGRAM_API_BASE}/bot{token}/{method}"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, json=params or {})
        data = resp.json()
    except httpx.TimeoutException as exc:
        raise RuntimeError("Telegram API request timed out. Check your internet connection.") from exc
    except httpx.HTTPError as exc:
        safe = redact_secrets(str(exc), (token,))
        raise RuntimeError(f"Network error contacting Telegram API: {safe}") from exc
    except ValueError as exc:
        raise RuntimeError("Telegram API returned invalid JSON.") from exc

    if not data.get("ok"):
        code = data.get("error_code", resp.status_code)
        desc = redact_secrets(str(data.get("description", "Unknown Telegram error")), (token,))
        if code in (401, 404):
            raise ValueError(f"Invalid Telegram bot token (HTTP {code}: {desc}).")
        raise RuntimeError(f"Telegram API error ({code}): {desc}")
    return data["result"]


def validate_bot_token(token: str) -> dict[str, Any]:
    """Validate token with Telegram ``getMe`` and return bot user dict."""
    cleaned = token.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Bot token contains spaces — copy the exact token from @BotFather without spaces.")
    if not cleaned or ":" not in cleaned:
        raise ValueError("Bot token format looks invalid (expected '<digits>:<secret>').")
    return telegram_api_call(cleaned, "getMe", timeout_s=15.0)


def capture_user_id_interactive(
    token: str,
    bot_username: str,
    timeout_s: float = 120.0,
    input_fn: Callable[[str], str] = input,
    api_fn: Callable[..., Any] | None = None,
) -> int:
    """Poll ``getUpdates`` up to ``timeout_s`` to capture and confirm the user's Telegram ID."""
    call_api = api_fn or telegram_api_call
    print(f"\nOpen Telegram, search for @{bot_username}, tap Start, and send ANY message (e.g. 'hi').")
    print(f"Waiting up to {int(timeout_s)} seconds for your message...")

    offset = 0
    # Snapshot existing updates so we advance past stale messages only if rejected
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = max(1.0, deadline - time.monotonic())
        poll_timeout = min(5, int(remaining))
        updates = call_api(
            token,
            "getUpdates",
            params={"offset": offset, "timeout": poll_timeout, "allowed_updates": ["message"]},
            timeout_s=float(poll_timeout + 10),
        )
        for upd in updates or []:
            upd_id = int(upd.get("update_id", 0))
            offset = upd_id + 1
            msg = upd.get("message") or {}
            sender = msg.get("from") or {}
            uid = sender.get("id")
            if not uid:
                continue
            first = str(sender.get("first_name", "")).strip()
            last = str(sender.get("last_name", "")).strip()
            uname = str(sender.get("username", "")).strip()
            full_name = " ".join(p for p in (first, last) if p) or "Telegram User"
            handle = f" (@{uname})" if uname else ""
            print(f"\nReceived message from: {full_name}{handle} | numeric ID: {uid}")
            ans = input_fn("Add this user to allowed_user_ids? (y/n): ").strip().lower()
            if ans in ("y", "yes"):
                return int(uid)
            print("Ignored. Waiting for another message...")

    raise TimeoutError("Timed out after 120s waiting for a Telegram message.")


def ensure_runtime_directories(ready_dir: Path = READY_TO_POST_ROOT) -> None:
    """Create ready_to_post/, logs/, and .tmp/ directories."""
    ready_dir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_ROOT.mkdir(parents=True, exist_ok=True)


def run_setup(
    add_user: bool = False,
    config_path: Path = SERVER_CONFIG_PATH,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run first-time bot setup or add an authorized user to existing config."""
    checks = check_prerequisites()
    if not print_prereq_report(checks):
        print("Fix the FAILED prerequisites above and re-run 'python setup_bot.py'.")
        return 1

    if add_user:
        try:
            cfg = load_server_config(config_path)
        except ConfigError as exc:
            print(f"Cannot add user: {exc}")
            return 1

        try:
            me = validate_bot_token(cfg.telegram_token)
        except (ValueError, RuntimeError) as exc:
            print(f"Bot token validation failed: {exc}")
            return 1

        bot_username = str(me.get("username", "your_bot"))
        print(f"Connected to @{bot_username}.")
        try:
            new_uid = capture_user_id_interactive(cfg.telegram_token, bot_username, input_fn=input_fn)
        except TimeoutError as exc:
            print(str(exc))
            return 1

        if new_uid not in cfg.allowed_user_ids:
            cfg.allowed_user_ids.append(new_uid)
        ensure_runtime_directories(cfg.resolved_ready_to_post_dir())
        save_server_config(cfg, config_path)
        telegram_api_call(
            cfg.telegram_token,
            "sendMessage",
            params={"chat_id": new_uid, "text": "Setup complete! You are now authorized to use Meherr Reel Bot."},
        )
        print(f"Added user {new_uid} and updated {config_path}.")
        return 0

    # Full first-time setup
    bot_token = ""
    bot_username = ""
    while True:
        raw_tok = input_fn("Paste your Telegram Bot token from @BotFather (or 'q' to quit): ").strip()
        if raw_tok.lower() in ("q", "quit", "exit"):
            return 1
        try:
            me = validate_bot_token(raw_tok)
            bot_token = raw_tok
            bot_username = str(me.get("username", "your_bot"))
            print(f"Token valid! Connected to bot @{bot_username}.")
            break
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc}")

    try:
        user_id = capture_user_id_interactive(bot_token, bot_username, input_fn=input_fn)
    except TimeoutError as exc:
        print(str(exc))
        return 1

    cfg = ServerConfig(
        telegram_token=bot_token,
        allowed_user_ids=[user_id],
        ready_to_post_dir="ready_to_post",
        telegram_target_mb=45,
        notify_on_start=True,
        auto_update_ytdlp=False,
        one_tap=OneTapDefaults(),
    )
    ensure_runtime_directories(cfg.resolved_ready_to_post_dir())
    save_server_config(cfg, config_path)

    try:
        telegram_api_call(
            bot_token,
            "sendMessage",
            params={
                "chat_id": user_id,
                "text": "Setup complete! Send any YouTube link here to build a 30s muted Instagram Reel.",
            },
        )
        print(f"Sent 'Setup complete' test message to user {user_id}.")
    except Exception as exc:
        print(f"Warning: config saved, but test message failed: {exc}")

    print("\n=== Setup Complete ===")
    print(f"Config written to: {config_path}")
    print("Created directories: ready_to_post/, logs/, .tmp/")
    print("\nNext steps:")
    print("  1. Test the bot in PowerShell:   .\\start_bot.ps1")
    print("  2. Enable Windows autostart:     .\\install_autostart.ps1")
    print("  3. Add another Telegram user:    python setup_bot.py --add-user")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Configure Meherr Reel Studio Telegram Bot.")
    parser.add_argument(
        "--add-user",
        action="store_true",
        help="Capture and authorize an additional Telegram user ID in config/server.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_setup(add_user=bool(args.add_user))


if __name__ == "__main__":
    raise SystemExit(main())
