"""Download open-license Google Fonts required for Telugu & English Reel subtitles."""

from __future__ import annotations

import logging
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.constants import ASSETS_FONTS_DIR  # noqa: E402

logger = logging.getLogger("meherr_reel_studio.fetch_fonts")

FONT_SOURCES: dict[str, tuple[str, ...]] = {
    "NotoSansTelugu-Bold.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/notosanstelugu/NotoSansTelugu%5Bwdth%2Cwght%5D.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/notosanstelugu/NotoSansTelugu%5Bwdth%2Cwght%5D.ttf",
    ),
    "NotoSansTelugu-Medium.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/notosanstelugu/NotoSansTelugu%5Bwdth%2Cwght%5D.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/notosanstelugu/NotoSansTelugu%5Bwdth%2Cwght%5D.ttf",
    ),
    "NotoSerifTelugu-Regular.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/notoseriftelugu/NotoSerifTelugu%5Bwght%5D.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/notoseriftelugu/NotoSerifTelugu%5Bwght%5D.ttf",
    ),
    "Poppins-Medium.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Medium.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/poppins/Poppins-Medium.ttf",
    ),
    "Poppins-SemiBold.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-SemiBold.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/poppins/Poppins-SemiBold.ttf",
    ),
    "PlayfairDisplay-Italic.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf",
        "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf",
    ),
}


def _download_with_retries(urls: tuple[str, ...], dest: Path, retries: int = 3, timeout_s: float = 20.0) -> None:
    last_exc: Exception | None = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "meherr-reel-studio/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = resp.read()
                if len(data) < 10_000:
                    raise ValueError(f"Downloaded font payload too small ({len(data)} bytes) from {url}")
                tmp = dest.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(min(4.0, 0.8 * attempt))
    raise RuntimeError(f"Failed to download {dest.name} after retries: {last_exc}")


def ensure_bundled_fonts(fonts_dir: Path = ASSETS_FONTS_DIR) -> tuple[list[Path], list[str]]:
    """Ensure all OFL fonts exist in ``assets/fonts/``, downloading missing ones cleanly.

    Returns ``(present_files, errors)``. Never raises on download failure so system font fallbacks still work.
    """
    fonts_dir.mkdir(parents=True, exist_ok=True)
    present: list[Path] = []
    errors: list[str] = []

    for filename, urls in FONT_SOURCES.items():
        dest = fonts_dir / filename
        if dest.is_file() and dest.stat().st_size >= 10_000:
            present.append(dest)
            continue
        try:
            _download_with_retries(urls, dest)
            present.append(dest)
            logger.info("Downloaded font: %s", dest.name)
        except Exception as exc:
            msg = f"{filename}: {exc}"
            errors.append(msg)
            logger.warning("Font download failed (%s); will fall back to Windows system fonts.", msg)

    return present, errors


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    present, errors = ensure_bundled_fonts(ASSETS_FONTS_DIR)
    print(f"Fonts available in {ASSETS_FONTS_DIR}: {len(present)}/{len(FONT_SOURCES)}")
    if errors:
        print("Warnings (fallback fonts Nirmala UI / Segoe UI will be used for missing files):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1 if not present else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
