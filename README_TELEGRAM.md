# Meherr Reel Studio — Telegram Bot & One-Tap Pipeline

Turn any YouTube song/video link sent from your phone into a muted **1080×1920, 30fps** continuous 30-second Instagram Reel with the **Meherr Dark Trademark Filter**, packaged in `ready_to_post/` and delivered straight back to your Telegram chat.

- **Long polling only**: no webhooks, no open firewall ports, no port forwarding, no Tailscale.
- **Strict allowlist**: updates from any Telegram user ID not in `allowed_user_ids` are silently ignored (only the numeric ID is logged).
- **Muted exports (`-an`)**: Instagram music is always added manually from Instagram's in-app library using the `Song:` and `Trimmed from:` hints.

---

## 1. Prerequisites & Installation

Ensure Python 3.11+ and system FFmpeg (`ffmpeg` + `ffprobe` with `libass` and `libharfbuzz`) are on `PATH`.

```powershell
# Activate your virtual environment
.\.venv\Scripts\Activate.ps1

# Install / update dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. First-Time Setup (`setup_bot.py`)

1. Open Telegram, message `@BotFather`, run `/newbot`, and copy your bot token.
2. Run the setup wizard in PowerShell:

```powershell
python setup_bot.py
```

The wizard will:
- Verify Python, FFmpeg/ffprobe, `h264_nvenc` (warn-only), `yt-dlp`, and internet access.
- Validate your `@BotFather` token with `getMe`.
- Ask you to send any message to your bot, capture your numeric Telegram ID automatically, and ask for `(y/n)` confirmation.
- Write `config/server.json` (git-ignored) and create `ready_to_post/`, `logs/`, and `.tmp/`.
- Send a `"Setup complete"` test message to your Telegram chat.

To authorize another Telegram user later:

```powershell
python setup_bot.py --add-user
```

---

## 3. Starting the Bot & Windows 11 Autostart

### Manual Start (for testing)

```powershell
.\start_bot.ps1
```

`start_bot.ps1` activates `.venv`, creates `logs/`, runs `python -m bot.telegram_bot`, restarts automatically after 10 seconds on non-zero exit codes, and stops cleanly on exit code `0`.

### Register Windows Autostart (Scheduled Task)

```powershell
.\install_autostart.ps1
```

This registers the Scheduled Task **"Meherr Reel Bot"** to run at Windows logon (hidden PowerShell window, allowed on batteries, restarts up to 3 times on failure every 1 minute, no execution time limit, single instance).

To remove autostart later:

```powershell
.\uninstall_autostart.ps1
```

### Start / Stop the Scheduled Task Manually

```powershell
# Start immediately in the background
Start-ScheduledTask -TaskName "Meherr Reel Bot"

# Check status
Get-ScheduledTask -TaskName "Meherr Reel Bot" | Select-Object TaskName, State

# Stop the background task
Stop-ScheduledTask -TaskName "Meherr Reel Bot"
```

You can also manage it in **Task Scheduler** (`taskschd.msc` → Task Scheduler Library → **Meherr Reel Bot**).

### Important Laptop Power Settings (Windows 11)

So your laptop keeps processing Telegram links while sitting on your desk:

1. **Disable Sleep While Plugged In**:
   - Open **Settings → System → Power & battery → Screen, sleep, & hibernate timeouts**.
   - Set **Plugged in → Put my device to sleep after** to **Never**.
2. **Laptop Lid-Close Setting**:
   - Open **Control Panel → Hardware and Sound → Power Options → Choose what closing the lid does**.
   - Set **When I close the lid (Plugged in)** to **Do nothing**, then click **Save changes**.

---

## 4. Bot Commands & Message Overrides

### Commands
- `/start` — Quick start guide with an example link.
- `/help` — Full list of overrides and commands.
- `/pick <url> [overrides]` — Detect and preview the top 5 candidate timestamps before rendering.
- `/pickmode [on|off]` — Toggle default candidate picker mode for incoming links (persisted in `config/server.json`).
- `/history` — Show the last 6 folders in `ready_to_post/` with **Send** and **Del** buttons.
- `/cleanup [days|all]` — Preview disk space to free from old `ready_to_post/` folders and confirm deletion.
- `/targetmb [10-49]` — View or set `telegram_target_mb` (e.g., `25`–`35` MB for faster phone uploads) and save it to `config/server.json`.
- `/nvenc` — Show RTX NVENC / `libx264` encoder diagnostic (GPU & driver status).
- `/status` — Current render stage, percentage, elapsed time, and queue length.
- `/queue` — List active and queued jobs.
- `/cancel` — Cancel the current render immediately and clean `.tmp/`.
- `/last` — Re-send the four messages for the most recent completed Reel.
- `/captions` — View all 3 caption variants (Short, Poetic, CTA) + hashtags for the last Reel.
- `/preset` — Display active Signature Filter and `one_tap` defaults.
- `/updateytdlp` — Run `pip install -U yt-dlp` inside `.venv` and report the new version.
- `/ping` — Check uptime, NVENC/libx264 encoder diagnostic summary, target upload size, and free disk space.

### Optional Overrides (after any YouTube URL)
Paste any of these after the link (unknown words are ignored):
- `20s`, `30s`, `45s` — clip duration
- `solid` or `blur` — 16:9 backdrop style
- `grain=NN` — film grain intensity (`6`–`24`)
- `hook=Your text` — custom opening hook (max 6 words)
- `nohook` — disable opening hook text
- `loop` — enable 0.5s loop crossfade
- `subs` / `subs!` / `nosubs` — turn audio-transcribed subtitles ON (`subs`), force ON even when confidence is low (`subs!`), or OFF (`nosubs`; defaults to `one_tap.subtitles_default` in `config/server.json`, which is `false`).
- `style=gold|pop|neon|minimal` — subtitle visual style (`gold` karaoke highlight is default; `pop` word-by-word reveal; `neon` cyan/magenta glow; `minimal` clean white fade).
- `subpos=below|over` — `below` (default, dark canvas `y` 1300–1500 keeping bottom 420 px clear) or `over` (lower-third over the video with a dark contrast scrim).
- `offset=+0.3` / `-0.3` — shift subtitle timing within `±3` seconds.
- `beat` — add a subtle `+2%` scale pulse synced to detected audio beats.
- `notitle` — hide the top song title overlay (`0.2s–2.4s`).
- **Pasting lyrics under the link** — put blank-line-separated lyric blocks on the lines below the URL (`line 1 = Telugu`, `optional line 2 = English`). Subtitles automatically run in **Lyrics mode** (your exact text kept untouched, aligned to audio).
- `pick` / `autopick` (`nopick`) — preview top 5 moments before rendering (`pick`), or force immediate auto-best render (`autopick`) when `/pickmode` is ON.
- `start=MM:SS` — skip auto window finder and start at `MM:SS`

Example (auto mode + gold style):
```text
https://youtu.be/VIDEO_ID 30s solid subs style=gold beat
```

Example (lyrics mode — sharp Telugu + English alignment):
```text
https://youtu.be/VIDEO_ID 30s style=pop
నువ్వంటే నాకు ప్రాణం
You are my very breath

మౌనం కూడా పాటైంది
Even silence became a song
```

### How Subtitles Work (Accuracy, Confidence, Cache & Optional Tools)
- **Audio-first transcription**: Subtitles are timed directly from the trimmed clip's audio using `faster-whisper` (`large-v3` on CUDA with automatic fallback to `medium` then CPU `int8`), chunked on natural pauses and Telugu grapheme boundaries, never splitting consonant+vowel clusters.
- **Why YouTube captions are only a hint**: YouTube's built-in captions often have inaccurate timestamps or auto-generated errors, so they are **never** used directly as text or timing. In auto mode they are used only for `initial_prompt` spelling context and per-line cross-checking (only when normalized similarity `>= 0.75`).
- **Confidence gating (`subtitles.min_confidence`, default `60%`)**: Auto mode combines Whisper word probability, VAD speech coverage, language confidence, and caption similarity. If confidence falls below `60%`, subtitles are skipped instead of burning wrong words, and Message 4 tells you how to reply (`subs!` to force or paste lyrics under the link). Instrumental clips with no singing skip subtitles cleanly.
- **Honest accuracy note for sung Telugu**: Automated speech recognition struggles on heavy instrumentation, high reverb, and stylized Telugu vocals. **Pasting your Telugu (+ optional English) lyrics directly beneath the link gives dramatically better accuracy.**
- **Lyrics cache (`lyrics_cache/<song>.json`)**: Pasted and aligned lyrics are saved by song name. When you send the same song again, the cached lyrics are reused automatically and noted in Message 4 (`lyrics from your earlier upload`).
- **Optional higher-accuracy installs** (`pip install -r requirements-optional.txt`): installs `stable-ts` (tighter forced lyric alignment) and `demucs` (vocal isolation controlled by `subtitles.isolate_vocals` in `config/server.json`, skipped gracefully when unavailable or VRAM is low).
- **Fonts**: Open-license fonts (`Noto Sans Telugu`, `Noto Serif Telugu`, `Poppins`, `Playfair Display`) are bundled in `assets/fonts/` via `python scripts/fetch_fonts.py`, with automatic Windows font fallback (`Nirmala UI` / `Segoe UI`). Startup also runs an `ass` filter self-test saved to `logs/subtitle_selftest.png` and reported in `/ping`.

---

## 5. How I use it from my phone

1. **Share a YouTube link**: On your phone in YouTube (or YouTube Music), tap **Share → Copy link**, paste it into your private Telegram bot chat (optionally add overrides like `subs`, `solid`, `pick`, or `start=01:14`), and send.
2. **Wait for the 4-message drop**: The bot edits a single progress message (`Reading video info` → `Finding best 30s` → `Downloading 1080p` → `Rendering xx%` → `Packaging` → `Uploading X.X MB to Telegram...`) and then sends **4 messages**:
   - **Message 1**: The muted 1080×1920 30fps Reel (`< 45 MB`), ready to save to your phone's gallery.
   - **Message 2**: Caption alone in a single tap-to-copy code block.
   - **Message 3**: Hashtags alone in a single tap-to-copy code block.
   - **Message 4**: `Song:`, `Trimmed from: MM:SS - MM:SS (...)`, and `Subtitles: on/off/...` plus quick re-render buttons across 3 rows (**Try another part**, **Solid/Blur backdrop**, **More grain**; **No hook / With hook**, duration **20s / 30s / 45s**; looks **Meherr Dark / Noir / Warm Ember / Cold Teal**), all preserving your subtitle choice.
3. **Post to Instagram**:
   - Save the video from **Message 1** to your phone.
   - Open Instagram Reels, pick the saved video, tap **Audio**, search the **Song** shown in **Message 4**, and scrub to the **Trimmed from** timestamp.
   - Tap **Message 2** to copy the caption and **Message 3** to copy the hashtags, paste into Instagram, and publish.
