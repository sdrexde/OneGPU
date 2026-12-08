# OneGPU

**One GPU, many AI workloads.** OneGPU lets a single consumer graphics card (built and tested on an
RTX 3060 with 12 GB) take turns between ComfyUI, Ollama, llama.cpp servers, TTS servers and
more - from a web dashboard, a small JSON API, or as an **MCP server** that AI agents
(Claude Code and others) can use as tools.

> 🇩🇪 Eine Grafikkarte, viele KI-Dienste: OneGPU schaltet die GPU per Klick (oder per KI-Agent)
> zwischen Bildern, Videos, Musik, Sprachmodellen und Sprachausgabe um. Die Oberfläche ist
> derzeit auf Deutsch.

## Why

Image, video, LLM and TTS models each want most of the VRAM. Running two at once means
out-of-memory errors or a model silently falling back to the CPU. OneGPU makes switching
**exclusive and explicit**: it stops everything else - including the *whole* Ollama service,
because clients that ping Ollama would otherwise reload a model behind your back - then
starts the target and waits until it answers.

## Features

| | |
|---|---|
| **Mode switch** | ComfyUI, Video, Ollama + any number of systemd services with a health URL (e.g. `llama-server`) |
| **Images** | Z-Image Turbo text-to-image, optional LoRA |
| **Editing** | FLUX.2 Klein instruction editing ("make the jacket red") - the photo stays, the change happens |
| **Video** | Wan 2.2 image-to-video (14B, GGUF Q4 + 4-step LoRA) - a 5 s clip in ~8 min on a 3060 |
| **Music** | ACE-Step 1.5 Turbo instrumental tracks |
| **Voice** | optional tab for a TTS service (speak, design and clone voices) |
| **MCP** | `status`, `switch_mode`, `generate_image`, `edit_image`, `generate_video` + `video_status`, `generate_music`, gallery tools |
| **Security** | token for API/MCP, password login for the dashboard (PBKDF2), path-traversal-safe file access |

Long jobs (video) run in the background: `generate_video` returns a `job_id` immediately and
switching away is blocked until the job is done.

## Quick start

Requirements: Linux with systemd, an NVIDIA GPU + driver, Docker with the NVIDIA Container
Toolkit, Python ≥ 3.11.

```bash
git clone <this repo> onegpu && cd onegpu
sudo scripts/setup_comfyui.sh /opt/comfyui              # ComfyUI container + ComfyUI-GGUF
sudo scripts/download_models.sh /opt/comfyui/storage-models/models image edit   # ~20 GB
sudo deploy/install.sh                                   # installs to /opt/onegpu, starts the service
sudo nano /opt/onegpu/config.toml && sudo systemctl restart onegpu
```

The installer prints the generated dashboard password (also in `data/initial_password.txt` -
delete it after changing the password). Open `http://<bind>:8189`.

Video and music are off by default; download their models
(`download_models.sh … video music`) and set `enabled = true` in `[models.video]` / `[models.music]`.

## Configuration

Everything machine-specific lives in `config.toml` (see [`config.example.toml`](config.example.toml)).
Extra workloads are just entries like this:

```toml
[[services]]
name = "qwen"                 # becomes a mode in the dashboard and MCP
label = "Qwen"
description = "llama-server, chat + vision"
service = "llama-qwen"        # systemd unit
url = "http://127.0.0.1:8092" # health check: <url>/health
```

## Use it from an AI agent (MCP)

```bash
claude mcp add --transport http onegpu http://<host>:8189/mcp \
  --header "X-OneGPU-Token: $(sudo cat /opt/onegpu/data/token)"
```

Then e.g. *"switch the GPU to video and animate claude/gen_00185_.png with a slow push-in"*.

## API

All routes need the header `X-OneGPU-Token` (or `?token=`):
`GET /api/status`, `GET /api/config`, `POST /api/switch {mode}`, `POST /api/generate`,
`POST /api/edit`, `POST /api/video` → `GET /api/video/<job_id>`, `GET /api/videos`,
`POST /api/music`, `GET /api/outputs`, `GET /outputs/<path>`.

## Backup & disaster recovery

See [docs/RECOVERY.md](docs/RECOVERY.md) - everything needed to rebuild a machine from scratch.

## License

MIT
