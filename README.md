# clipagent

An open-source AI clipping agent that turns long videos (podcasts, interviews, streams, talks) into short vertical clips ready to post. It's an open-source alternative to Opus Clip.

```
long video / URL ──► transcribe (Whisper, word timestamps)
                 ──► find highlights + score virality (Claude or Gemini + heuristics)
                 ──► reframe to 9:16: follow the active speaker · split-screen · blurred full frame
                 ──► animated captions, hook title, emoji, B-roll cutaways
                 ──► review, edit and download in the web UI
```

## Features

| | |
|---|---|
| **Highlight detection** | Claude or Gemini (whichever key you provide) reads the timestamped transcript and picks self-contained moments with a hook and a payoff. It also writes a title, a description, hashtags and B-roll ideas. Without an API key, a heuristic scorer takes over. |
| **Virality score** | 0–100 per clip, broken down into hook, flow, value, emotion, pacing and trend. |
| **Active-speaker detection** | Faces are tracked through the clip, and the system measures how much each mouth moves compared with the rest of the face, during moments with speech. The camera follows whoever is talking and cuts at the moment the speaker changes. |
| **Split-screen** | When two people take turns talking and don't fit in one vertical frame, each gets half of the screen, stacked top and bottom. |
| **Blur layout** | Screen recordings, slides and other footage without faces keep the whole frame, placed over a blurred copy of itself. |
| **Captions** | 1–3 words at a time. The word being spoken is highlighted and pops in. Font, size, color and case are all adjustable, and the hook title shows for the first 3 seconds. |
| **Emoji** | An emoji pops above the caption on visual words ("money" 💰, "fire" 🔥, "love" ❤️, …). |
| **B-roll** | Short stock-footage cutaways from your own folder of clips, Pexels or Pixabay (both free API keys). |
| **Web UI + editor** | Upload a file or paste a link, watch progress, browse clips by score, trim on the transcript, change title, layout and styling, re-render and download. |

## What you need

| Item | Needed? | How |
|---|---|---|
| Python 3.10+ and **ffmpeg** | yes | the installer handles both, or use Docker |
| **An AI key**: `ANTHROPIC_API_KEY` *or* `GEMINI_API_KEY` | strongly recommended | Claude: [console.anthropic.com](https://console.anthropic.com) · Gemini: [aistudio.google.com/apikey](https://aistudio.google.com/apikey). Without one, clip picks come from heuristics only. If both are set, Claude is used unless you pass `--llm-provider gemini`. |
| An NVIDIA GPU | optional | Transcription runs 5–10× faster. Use `install.sh --gpu` or the GPU Docker image. |
| `PIXABAY_API_KEY` or `PEXELS_API_KEY` | only for stock B-roll | Free at [pixabay.com/api/docs](https://pixabay.com/api/docs/) (key shown right after signup) or [pexels.com/api](https://www.pexels.com/api/). With both set, Pexels is tried first and Pixabay fills in. `--broll-dir` works without either. |
| YouTube cookies | only for YouTube links on servers | `--cookies-from-browser chrome`, `YTDLP_COOKIES=/path/cookies.txt`, or the file's contents in `YTDLP_COOKIES_TXT` |
| Internet on first run | yes | Downloads the Whisper model (`small` ≈ 480 MB) and the face model (230 KB) once, then caches them. |

Run `clipagent doctor` at any time to see what's set up and what's missing. Add `--online` to test each API key with a real (free) request: if a key "doesn't work", this shows the error.

## Install

**Installer (macOS / Linux)**: installs ffmpeg, creates `.venv`, installs everything, downloads the models and runs `doctor`:

```bash
git clone <this repo> && cd cliping-agent-
./scripts/install.sh            # add --gpu on Linux with an NVIDIA card
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

**Docker:**

```bash
cp .env.example .env            # add your keys
docker compose up --build       # http://localhost:8000
docker compose --profile gpu up --build clipagent-gpu   # NVIDIA GPU (needs nvidia-container-toolkit)
```

**Manual:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"         # core + web UI
cp .env.example .env            # add your keys
clipagent setup                 # download models now instead of on first run
```

Keys are read from the environment, from `./.env`, or from `~/.config/clipagent/.env`.

## Use it

### Web UI

```bash
clipagent serve                 # landing page: http://localhost:8000 · studio: http://localhost:8000/app
```

To run it on a server, set `CLIPAGENT_WEB_TOKEN` in `.env` to password-protect it, then start it with `clipagent serve --host 0.0.0.0`.

The landing page at `/` is built for search and sharing. It has a title, description and canonical URL, Open Graph and Twitter cards with a share image, schema.org `SoftwareApplication` and `FAQPage` data, and `robots.txt` and `sitemap.xml`. When you host it, set `CLIPAGENT_PUBLIC_URL` so those links use your domain. The studio at `/app` is marked `noindex`. All styling lives in `clipagent/web/static/theme.css`, which both pages share.

### Command line

```bash
clipagent podcast.mp4                                   # 5 clips into ./clips
clipagent "https://youtu.be/..." -n 8 --cookies-from-browser chrome
clipagent talk.mp4 --emoji --broll                      # emoji + stock B-roll (Pexels/Pixabay)
clipagent talk.mp4 --broll-dir ~/stock                  # B-roll from your own clips
clipagent interview.mp4 --layout split                  # force split-screen
clipagent talk.mp4 --min 20 --max 45 --highlight-color FFD400
clipagent talk.mp4 --dry-run                            # find and score only
clipagent talk.mp4 --llm-provider gemini                # use Gemini even if a Claude key is set
clipagent talk.mp4 --llm-model gemini-2.5-pro           # pick a specific model
clipagent talk.mp4 --no-llm                             # fully offline
```

Output:

```
clips/
  01_84_the-biggest-mistake-i-made.mp4
  02_79_why-most-startups-fail.mp4
  clips.json   # timings, title, description, hashtags, scores, layout, B-roll, emoji per clip
```

### As a library

```python
from clipagent import Settings, run_pipeline

clips = run_pipeline("talk.mp4", "out", Settings(num_clips=3, emoji=True))
```

## Host the studio for everyone (Modal)

The studio needs ffmpeg, Whisper and a few GB of RAM, so it runs on [Modal](https://modal.com). Modal's free Starter plan includes $30 of compute a month. One container (2 cores, 4 GB, more when busy) works on two projects at once and shuts down when idle. It doesn't use a GPU: the CPU transcribes a 30-minute video in roughly 1 to 4 minutes. Check [Modal's pricing](https://modal.com/pricing) for current rates.

Optional: set the repository variable `CLIPAGENT_GPU` to `T4` to transcribe on a cloud GPU with a more accurate model. It is billed while it runs. If no GPU is free within 10 minutes, the studio uses the CPU instead.

In **public mode**, which the Modal app turns on:
- each visitor only sees their own projects
- each visitor can process one video at a time
- uploads are limited to 500 MB and 30 minutes (change with `CLIPAGENT_MAX_UPLOAD_MB` and `CLIPAGENT_MAX_MINUTES`)
- projects are deleted after 24 hours
- visitors can edit their clips, up to 15 clips per project and 3 re-renders waiting at once (`CLIPAGENT_MAX_PROJECT_CLIPS`, `CLIPAGENT_MAX_PENDING_RENDERS`). `CLIPAGENT_EDITING=0` turns the editor off.
- visitors upload files only. `CLIPAGENT_LINKS=1` turns links on.

**Deploy from your computer:**

```bash
pip install modal
modal setup                     # opens the browser to log in
modal deploy deploy/modal/app.py
```

**Or let GitHub deploy it** on every push to `main`:
1. In Modal, go to **Settings → API Tokens → New Token** and copy the token ID and secret.
2. In GitHub, open the repo's **Settings → Secrets and variables → Actions** and add two repository secrets: `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. Run the workflow from **Actions → "deploy studio (Modal)" → Run workflow**. The log prints the URL, `https://<workspace>--clipagent-web.modal.run`.

**Keys for the hosted studio (optional):** add any of these as GitHub repository secrets. The deploy copies them into a Modal Secret called `clipagent-env`.

| Secret | What it does |
|---|---|
| `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` | AI-picked clips. All visitors' transcripts use your quota. |
| `YTDLP_COOKIES_TXT` | YouTube links. See below. |

You can also attach your own Modal Secrets by name with the repository variable `CLIPAGENT_MODAL_SECRETS`.

**YouTube links:** YouTube blocks downloads from cloud servers ("Sign in to confirm you're not a bot"). Visitors can always upload the file instead. To make links work:
1. Sign in to YouTube in Chrome or Firefox. Using a spare Google account is best, because YouTube may flag accounts used this way.
2. Install the **Get cookies.txt LOCALLY** extension, open youtube.com, and export the cookies.
3. Open the downloaded `cookies.txt` and paste its whole contents into a GitHub secret named `YTDLP_COOKIES_TXT`.
4. Run **Actions → "deploy studio (Modal)" → Run workflow**.

The cookies expire after a while (often a few weeks). When links start failing again, export fresh ones and repeat steps 3–4. Even with cookies, YouTube sometimes blocks server downloads anyway.

**Link the website to the studio:** in Vercel, add the env var `CLIPAGENT_STUDIO_URL` with the studio URL and redeploy. The "Open studio" buttons will then go to the hosted studio.

## How it works

- `highlights.py` scores every sentence-aligned window and keeps the best set that doesn't overlap. `llm.py` sends the transcript to Claude (`claude-opus-5-5`) or Gemini (by default the newest Flash model your key can use, falling back to older ones and then Flash-Lite when a model is busy; pin one with `GEMINI_MODEL`), asking for structured JSON output. The model's picks are snapped to word boundaries, re-scored by the heuristics, and the two scores are blended 60/40.
- `faces.py` decodes the clip once at 640 px. It runs YuNet face detection 6×/s, links detections into tracks, and measures mouth motion minus eye-area motion (which cancels head movement) for each face. Only moments with speech count. A hysteresis step picks the speaker so the camera doesn't flicker. Because the analysis is offline, each cut is moved back to the moment the new speaker started, so there is no lag.
- `reframe.py` turns the speaker track into a smooth virtual camera: it stays still for small movements, eases toward the subject when it moves, and hard-cuts on a speaker change. It can also decide on the split-screen layout. The result is compiled into an ffmpeg `crop` expression.
- `render.py` stacks the layers in this order: reframed video → B-roll → captions and title (libass) → emoji. Audio is normalized to −14 LUFS.
- `web/` is a FastAPI app with worker threads: `CLIPAGENT_WORKERS` projects at once (default 1), and a separate thread for re-renders from the editor. A project interrupted by a restart is retried once. Each project is a folder (`clipagent-data/jobs/<id>/`) that can be re-rendered at any time.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The 36 tests cover scoring, captions, emoji, the camera path, speaker selection, split detection, B-roll planning and the Pexels and Pixabay lookups, Claude and Gemini (against fake clients), the web API (a full job, edits, re-render, password protection), and end-to-end renders.

`scripts/make_two_speaker_video.py` builds a two-person test video with a known speaker schedule. On it, speaker detection agrees with the ground truth on 98.8% of frames.

## Roadmap

- Bring in the final web design
- Audio-visual speaker models (e.g. TalkNet) for crowded or low-light shots
- Caption style presets, background music, filler-word removal
- Posting to YouTube Shorts / TikTok / Instagram Reels

## License

MIT
