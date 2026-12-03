# Meherr Reel Studio

Local Windows 11 Instagram Reels studio (`1080×1920`, 9:16, 30fps, H.264 High, `yuv420p`, `+faststart`) with the consistent **Meherr Dark Trademark Filter**, muted (`-an`) exports by default, and optional Telugu + English floating ASS subtitles.

## Features

- **Signature Filter (`core/ffmpeg_utils.py` & `config/filter_preset.json`)**:
  - 16:9 blurred or solid (`#08080a`) backdrop with rounded corners (28px) and feathered edges, or optional smart 9:16 crop.
  - Trademark dark grade (`eq` + `colorbalance`), optional `.cube` LUT override, `PI/5` vignette, subtle unsharp, and film grain (`noise=alls=16:allf=t+u`) applied at 1080×1920 before overlays.
  - Named look presets: **Meherr Dark (Default)**, **Noir**, **Warm Ember**, **Cold Teal**.
  - Opening hook (0.0–1.8s, max 6 words) and `@meherr.verse` watermark strictly inside the Instagram safe zone (`x: 60–960`, `y: 250–1500`).
  - Hardware-accelerated `h264_nvenc` when supported by your GPU driver (tested via a 1-frame encode), with automatic `libx264` fallback.
- **Silent Reel Builder (`core/silent_builder.py` & `core/text_render.py`)**:
  - Image inputs: smart-center 9:16 crop, 2× upscale (`2160×3840`), smooth `zoompan` motion from frame 1.
  - Video inputs: trim/loop without zoompan.
  - 2× supersampled Pillow typography with soft drop shadow, subtle dark gradient scrim, and line-by-line cubic ease-out kinetic reveal.
  - Exports muted MP4, Cover JPG, and `caption.txt` (3 caption variants, 15–20 hashtags, Instagram audio search hint).
- **Famous Continuous Clipper (`core/continuous_clipper.py` & `core/youtube_clipper.py`) — Default Mode**:
  - Ranks up to 5 non-overlapping continuous 30s candidate windows via YouTube Most Replayed heatmap + 16kHz numpy/scipy audio energy & onset density, snapped cleanly to sung-phrase transitions or strong beats (`±1.5s`) and low-energy end points.
  - Final render downloads **only** the selected range at `>=1080p` (`download_ranges` + `force_keyframes_at_cuts`), trims accurately, applies the Signature Dark filter with 0.15s fade-in / 0.3s fade-out, and optionally burns flowing (`Floating`) Telugu + English subtitles inside the Instagram safe zone.
- **One-Tap Pipeline & Telegram Bot (`core/pipeline.py`, `bot/telegram_bot.py`, `README_TELEGRAM.md`)**:
  - Send any YouTube link to your private Telegram bot and receive a muted 1080×1920 30fps Reel (`<45 MB`), one-tap copy caption/hashtags block, and Song / Trimmed-from time frame with inline actions (`Try another part`, `Solid backdrop`, `More grain`).
  - Packaged atomically into `ready_to_post/<YYYY-MM-DD>_<HHMM>_<title>/` with full-quality `reel.mp4`, `reel_telegram.mp4`, `cover.jpg`, `caption.txt`, and `info.json`.
- **Telugu + English Subtitles (`core/subtitles.py`)**:
  - Grapheme-cluster-safe Telugu wrapping (never splits conjuncts/matras), `Nirmala UI` / `Gautami` / `Noto Sans Telugu` + `Segoe UI`, `Floating` / `Karaoke` / `Minimal` ASS styles, `±2.0s` sync offset preview, YouTube caption import, and optional `faster-whisper` word alignment.

## Windows 11 Setup

Ensure Python 3.11+ and system FFmpeg (`ffmpeg` + `ffprobe` with `libass` and `libharfbuzz`) are on `PATH`.

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install core dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Optional: install faster-whisper for automatic word-timestamp alignment
pip install -r requirements-optional.txt

# 4. Verify FFmpeg and NVENC support
ffmpeg -version
ffmpeg -hide_banner -f lavfi -i color=c=black:s=1280x720:d=0.1 -frames:v 1 -c:v h264_nvenc -f null -

# 5. Launch the Streamlit UI
streamlit run app.py
```

## CLI Examples

```powershell
# Continuous famous 30s reel (one-tap pipeline)
python cli.py clip "https://www.youtube.com/watch?v=VIDEO_ID" --duration 30

# Try candidate option #2 with a custom start or no hook
python cli.py clip "https://www.youtube.com/watch?v=VIDEO_ID" --option 2 --no-hook

# Silent Reel from a photo with quote, author, and Telugu+English subtitles
python cli.py silent --media "path\to\photo.jpg" --quote "In the quiet hours, even silence echoes." --author "Meherr" --duration 15 --song "Song Name" --music-start 01:14 --lyrics "lyrics.txt"
```

## Troubleshooting

- **NVENC falls back to `libx264`**: FFmpeg builds compiled against newer CUDA/NVENC SDKs require an up-to-date NVIDIA GeForce/Studio driver (e.g., driver 610+ for NVENC API 13.1). Update your NVIDIA driver or use the automatic `libx264` CRF 18 fallback.
- **Telugu characters show as boxes in subtitles**: Ensure `Nirmala.ttc` (built into Windows 11 `C:\Windows\Fonts`) is present and your FFmpeg build includes `--enable-libass` and `--enable-libharfbuzz` (gyan.dev full builds include both).
- **YouTube 1080p unavailable or blocked**: Some videos only offer lower resolutions or are age/geo-restricted. The studio warns when source height is `<1080p` and falls back to the best available format.
- **Temp files**: All intermediate files live in `.tmp/<job_id>/` inside the project folder and are automatically deleted after every job (including on failure).
