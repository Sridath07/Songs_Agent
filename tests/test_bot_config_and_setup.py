"""Tests for server.json config validation, token redaction, setup_bot.py, and legacy cleanup."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import setup_bot
from bot.config import (
    ConfigError,
    OneTapDefaults,
    ServerConfig,
    TokenRedactingFilter,
    configure_bot_logging,
    load_server_config,
    redact_secrets,
    save_server_config,
    validate_server_config,
)
from config.constants import PROJECT_ROOT


def test_server_config_validation_and_roundtrip(tmp_path: Path) -> None:
    cfg = ServerConfig(
        telegram_token="123456789:AAH_sample_token_value_1234567890",
        allowed_user_ids=[987654321],
        ready_to_post_dir="ready_to_post",
        telegram_target_mb=45,
        notify_on_start=True,
        auto_update_ytdlp=False,
        one_tap=OneTapDefaults(
            duration=30,
            hook_text=True,
            loop=False,
            subtitles_default=False,
            backdrop="blur",
            grain=16,
        ),
    )
    out = tmp_path / "server.json"
    save_server_config(cfg, out)
    loaded = load_server_config(out)
    assert loaded.telegram_token == cfg.telegram_token
    assert loaded.allowed_user_ids == [987654321]
    assert loaded.one_tap.grain == 16
    assert loaded.one_tap.subtitles_default is False

    # Invalid cases
    bad_cases = [
        {"telegram_token": "PASTE_YOUR_BOTFATHER_TOKEN_HERE", "allowed_user_ids": [1]},
        {"telegram_token": "badtoken", "allowed_user_ids": [1]},
        {"telegram_token": "123456789:AAH_sample_token_value_1234567890", "allowed_user_ids": []},
        {"telegram_token": "123456789:AAH_sample_token_value_1234567890", "allowed_user_ids": ["123"]},
        {
            "telegram_token": "123456789:AAH_sample_token_value_1234567890",
            "allowed_user_ids": [1],
            "one_tap": {"backdrop": "neon"},
        },
        {
            "telegram_token": "123456789:AAH_sample_token_value_1234567890",
            "allowed_user_ids": [1],
            "one_tap": {"grain": 99},
        },
    ]
    for bad in bad_cases:
        with pytest.raises(ConfigError):
            validate_server_config(bad)


def test_token_redaction_in_logs(tmp_path: Path) -> None:
    secret_tok = "777888999:AAHSecretBotTokenXYZ1234567890abcd"
    assert secret_tok not in redact_secrets(
        f"GET https://api.telegram.org/bot{secret_tok}/getUpdates failed for {secret_tok}",
        (secret_tok,),
    )

    log_file = tmp_path / "bot.log"
    bot_logger = configure_bot_logging(log_file=log_file, level=logging.INFO, token=secret_tok)
    try:
        bot_logger.info("Connecting to https://api.telegram.org/bot%s/getMe with %s", secret_tok, "100% ok")
        httpx_logger = logging.getLogger("httpx")
        httpx_logger.warning("HTTP Request: POST https://api.telegram.org/bot%s/sendMessage", secret_tok)
        for h in logging.getLogger().handlers:
            h.flush()
    finally:
        for h in list(logging.getLogger().handlers):
            logging.getLogger().removeHandler(h)
            h.close()

    content = log_file.read_text(encoding="utf-8")
    assert secret_tok not in content
    assert "<REDACTED" in content


def test_setup_bot_prerequisites_and_flow_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checks_pass = setup_bot.check_prerequisites(
        internet_checker=lambda: (True, "Reachable"),
        nvenc_detector=lambda: False,
        which_fn=lambda name: f"C:\\ffmpeg\\{name}.exe",
    )
    by_name = {c.name: c for c in checks_pass}
    assert by_name["Python version"].status == "PASS"
    assert by_name["FFmpeg on PATH"].status == "PASS"
    assert by_name["NVIDIA NVENC (h264_nvenc)"].status == "WARN"  # warn only!
    assert by_name["yt-dlp package"].status == "PASS"
    assert by_name["Internet access"].status == "PASS"
    assert setup_bot.print_prereq_report(checks_pass) is True

    checks_fail = setup_bot.check_prerequisites(
        internet_checker=lambda: (False, "Offline"),
        nvenc_detector=lambda: False,
        which_fn=lambda _name: None,
    )
    assert setup_bot.print_prereq_report(checks_fail) is False

    # Mock full interactive setup_bot.run_setup
    fake_tok = "999111222:AAH_test_bot_token_for_setup_123456"
    sent_calls: list[tuple[str, dict]] = []

    def fake_api(token: str, method: str, params=None, timeout_s=15.0):
        assert token == fake_tok
        sent_calls.append((method, dict(params or {})))
        if method == "getMe":
            return {"id": 999111222, "username": "meherr_test_bot"}
        if method == "getUpdates":
            return [
                {
                    "update_id": 10,
                    "message": {
                        "from": {"id": 555666777, "first_name": "Meherr", "username": "meherr"}
                    },
                }
            ]
        if method == "sendMessage":
            return {"message_id": 1}
        raise AssertionError(f"Unexpected method {method}")

    monkeypatch.setattr(setup_bot, "check_prerequisites", lambda: checks_pass)
    monkeypatch.setattr(setup_bot, "telegram_api_call", fake_api)
    monkeypatch.setattr(setup_bot, "ensure_runtime_directories", lambda _p: None)

    answers = iter([fake_tok, "y"])
    cfg_path = tmp_path / "config" / "server.json"
    rc = setup_bot.run_setup(add_user=False, config_path=cfg_path, input_fn=lambda _prompt: next(answers))
    assert rc == 0
    assert cfg_path.is_file()
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["telegram_token"] == fake_tok
    assert saved["allowed_user_ids"] == [555666777]
    assert any(m == "sendMessage" and "Setup complete" in p.get("text", "") for m, p in sent_calls)


def test_no_legacy_multi_shot_references_anywhere() -> None:
    assert not (PROJECT_ROOT / "core" / "shots.py").exists()
    needle = "mon" + "tage"
    scan_dirs = [
        PROJECT_ROOT / "core",
        PROJECT_ROOT / "bot",
        PROJECT_ROOT / "config",
        PROJECT_ROOT / "tests",
    ]
    files: list[Path] = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "cli.py",
        PROJECT_ROOT / "setup_bot.py",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "README_TELEGRAM.md",
        PROJECT_ROOT / "start_bot.ps1",
        PROJECT_ROOT / "install_autostart.ps1",
        PROJECT_ROOT / "uninstall_autostart.ps1",
    ]
    for d in scan_dirs:
        if d.exists():
            files.extend(p for p in d.rglob("*") if p.is_file() and p.suffix in {".py", ".json", ".md"})

    for fpath in files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            assert needle not in line.lower(), f"Found '{needle}' in {fpath}:{lineno}: {line}"
