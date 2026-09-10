# White Crane Generation (macOS / Apple Silicon)

A FAL.ai-style async inference server with two engines:

- **Text-to-image** — **Tongyi-MAI Z-Image-Turbo**, a fast distilled text-to-image diffusion model. Lavender dark-mode web UI, queue API.
- **Image-to-image** — **Black Forest Labs FLUX.2 Klein 9B**, a distilled 9B rectified-flow transformer for image edits. Auto-downloaded to the HF cache (gated — `HF_TOKEN` required).

Runs natively on macOS with Apple Silicon **MPS** acceleration (no Docker, no CUDA). Built for Apple M-series (M4, 32 GB RAM). ComfyUI-like **swap** keeps only one engine resident at a time (fits 32GB).

---

## Features

- **Async queue API** — submit a job, poll for status, fetch the result (mirrors FAL.ai's pattern)
- **Two engines** — `z_image_turbo` for text-to-image, `flux2_klein` via FLUX.2 Klein 9B for image-to-image (edit a reference image with a prompt). ComfyUI-like swap keeps only one resident on MPS (fits 32GB)
- **Web UI** — mode switch (Text to Image / Image to Image with FLUX.2 Klein 9B badge), prompt controls, size presets (T2I), reference-image upload (I2I), seed, history strip, live health status, dark/light toggle (lavender)
- **MPS acceleration** — runs on Apple Silicon via PyTorch's Metal Performance Shaders backend
- **Local weights for Z-Image** — loads `.safetensors` directly from disk; only tiny config/tokenizer files are fetched from HuggingFace
- **No Docker** — plain Python process; simple `python run.py` to start, `Ctrl+C` to stop

---

## Requirements

### Hardware

| Component | Tested |
|-----------|--------|
| Mac | Apple Silicon (M-series) — tested on M4 |
| Unified memory | 32 GB (model fits comfortably; 24 GB should work) |
| Disk (for models) | ~60 GB (20.7 GB Z-Image + ~40 GB Klein 9B cache) |

### Software

| Component | Version |
|-----------|---------|
| macOS | 14+ (any recent release) |
| Python | 3.11+ (use a venv) |

### Model files

**Z-Image-Turbo (~20.7 GB, local):** single-file exports hosted in the [`Comfy-Org/z_image_turbo`](https://huggingface.co/Comfy-Org/z_image_turbo) repo. Downloaded into your `models/` directory (default: `../models` relative to this repo, i.e. a sibling `models/` folder) with the expected layout:

```
models/
├── diffusion_models/
│   └── z_image_turbo_bf16.safetensors      (12.3 GB)
├── text_encoders/
│   └── qwen_3_4b.safetensors               (8.0 GB)
└── vae/
    └── ae.safetensors                      (335 MB)
```

| File | Size | Source |
|------|------|--------|
| `z_image_turbo_bf16.safetensors` | 12.3 GB | `Comfy-Org/z_image_turbo` → `split_files/diffusion_models/z_image_turbo_bf16.safetensors` (transformer) |
| `qwen_3_4b.safetensors` | 8.0 GB | `Comfy-Org/z_image_turbo` → `split_files/text_encoders/qwen_3_4b.safetensors` (Qwen3-4B text encoder) |
| `ae.safetensors` | 335 MB | `Comfy-Org/z_image_turbo` → `split_files/vae/ae.safetensors` (Flux-style VAE, 16 latent channels) |

**FLUX.2 Klein 9B (~40 GB, auto-downloaded, gated):** auto-downloaded on first start from the [gated HuggingFace repo](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) into `~/.cache/huggingface` (resumable). Requires accepting the Flux license on HF and `HF_TOKEN` in `.env` (see below). Swap keeps only one engine on MPS (fits 32GB).

---

## Installation

### 1. Clone or copy this repo

```bash
git clone https://github.com/ChairmanWCD/white-crane-generation.git
cd white-crane-generation
```

### 2. Set up a Python environment

Your system `python3` (macOS ships 3.9) is too old for modern torch/diffusers. Use Python 3.11+. If you have it via uv (or Homebrew), point the venv at it explicitly. Run each command on its **own line** — pasting them together can merge `activate` and `pip` into one broken command.

```bash
# 1. Create the venv with Python 3.11 (adjust path if yours differs)
/Users/agent/.local/bin/python3.11 -m venv .venv

# 2. Activate the venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements_zimage.txt
```

> `python` / `pip` are only available *after* activation (macOS has no bare `python` command). Installing PyTorch from PyPI pulls the Apple Silicon build, which provides MPS support out of the box.

### 3. Download model files

Run the download helper (resumable, ~20.7 GB total):

```bash
python download_models.py
```

This creates the `models/` folder (a sibling of this repo) with the layout shown above — exactly what `app.py` expects. To keep weights elsewhere, set `LOCAL_MODELS_DIR` before running.

### 4. Start the server

```bash
python run.py
```

- **First run:** downloads small config/tokenizer files from HuggingFace, then loads the local weights (~2 minutes)
- **Warmup:** a short 2-step inference runs on startup so the first real request is fast
- **Device:** defaults to `mps`; falls back to `cpu` if MPS is unavailable

When ready, you'll see:

```
=== Server ready! ===
  API:     http://localhost:8100
  Health:  http://localhost:8100/health
```

### 5. Open the UI

- On this machine: `http://localhost:8100`
- From the LAN: `http://<host-ip>:8100`
- API docs (Swagger): `http://<host-ip>:8100/docs`

#### Accessing from other computers on your network

The server binds to `0.0.0.0` (all interfaces) and listens on port `8100`, so any
computer on the same LAN can use the UI by browsing to:

```
http://192.168.1.202:8100
```

(Replace the IP with this Mac's address — find it with `ipconfig getifaddr en0`.)

- Result image URLs in API responses (`/generate`, `/submit`+`/result`) point at the
  Mac's auto-detected LAN IP. Override with `HOST_IP` or `BASE_URL` env vars if
  needed, or pass `"sync_mode": true` in the request body to get inline base64 data
  instead of URLs.
- If another machine can't connect, the usual culprit is Wi-Fi **client isolation**
  on the access point (blocks peer-to-peer LAN traffic) — check the router settings
  or use a wired connection.
- macOS firewall is disabled by default on this setup, so no extra permission is
  required. If you enable the firewall later, allow `python`/`python3.11` inbound
  connections on port 8100.

### 6. Stop the server

`Ctrl+C` in the terminal (or `kill $(lsof -ti :8100)` if it was backgrounded).

---

## Configuration

All settings are env-var overridable. For Klein, put `HF_TOKEN` in a local `.env` (gitignored) and `set -a; source .env; set +a` before `run.py`.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8100` | Server port |
| `DEVICE` | `mps` | Torch device (`mps` or `cpu`) |
| `TORCH_DTYPE` | `bfloat16` | Model dtype. `bfloat16` (native weights, stable on MPS with torch ≥2.13); `float16` is numerically unstable on MPS at high resolutions |
| `ZIMAGE_LOAD_MODE` | `local` | `local` = load from `.safetensors` files; `hf` = download full model from HuggingFace |
| `LOCAL_MODELS_DIR` | `../models` | Path to the `models/` folder |
| `HF_TOKEN` | _(empty)_ | HuggingFace token — **required for FLUX.2 Klein 9B** (gated). Also read as `HUGGING_FACE_HUB_TOKEN` |
| `KLEIN_MODEL_ID` | `black-forest-labs/FLUX.2-klein-9B` | HF repo for I2I engine |
| `MAX_QUEUE_SIZE` | `100` | Maximum queued jobs before rejecting with 429 |
| `MAX_RETRIES` | `2` | Retries per job on transient failure |
| `JOB_TTL_SECONDS` | `3600` | How long completed/failed jobs stay queryable |
| `BASE_URL` | `http://localhost:{PORT}` | Base URL for result image URLs |
| `PUBLIC_PORT` | `{PORT}` | Port used in result URLs |
| `HOST_IP` | _(empty)_ | Host IP used in result URLs when serving to the LAN |

Example:

```bash
PORT=9000 python run.py
```

---

## API Reference

Base URL: `http://<host>:8100`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI (lavender dark-theme; T2I = Z-Image Turbo, I2I = FLUX.2 Klein 9B badge) |
| `GET` | `/health` | Server health (`{"status":"ok","models":{"z_image_turbo":bool,"flux2_klein":bool}}` / `503` with error) |
| `POST` | `/generate` | Sync single-call generation — returns result inline (like FAL's `fal.run`) |
| `POST` | `/submit` | Submit a generation job → returns `request_id` + status/result URLs |
| `GET` | `/status/{request_id}` | Poll job status (`IN_QUEUE` / `IN_PROGRESS` / `COMPLETED` / `FAILED`) |
| `GET` | `/result/{request_id}` | Fetch result (images, seed, timings) when `COMPLETED` |
| `POST` | `/cancel/{request_id}` | Cancel a queued job |
| `GET` | `/api/history` | List recent output images (sorted by time, max 20) |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/output/{filename}` | Static image file |

### `POST /generate` — synchronous single-call

Generates images and returns the complete result in one connection. Same schema as `POST /submit` (see table above for parameters). Default `sync_mode=false` returns **file URLs** in the response body (same shape as `GET /result/{id}`).

```bash
curl -X POST http://<host>:8100/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a cute red panda reading a book in a library",
    "num_inference_steps": 4,
    "num_images": 2,
    "output_format": "png"
  }'
```

Response fields (identical to `GET /result/{id}` payload):

- `images`: array of `{url, width, height, content_type}`
- `seed`: integer seed used
- `prompt`: prompt string used
- `model`: `z_image_turbo` or `flux2_klein_4b`
- `timings`: `{generation_seconds, num_images, num_inference_steps}`

Images are saved to `output/` on the server and the response contains file URLs. Use `sync_mode=true` in the request body to get base64 data URIs inline instead of URLs.

### Submit parameters

```json
{
  "prompt": "a red panda reading a book, watercolor",
  "image_size": "square_hd",
  "num_inference_steps": 9,
  "guidance_scale": 0.0,
  "negative_prompt": "",
  "seed": 42,
  "num_images": 1,
  "output_format": "png"
}
```

| Field | Type | Default | Range |
|-------|------|---------|-------|
| `prompt` | string | _(required)_ | — |
| `image` | string (data URI) \| null | `null` | Base64 `data:image/...;base64,...` — when set uses FLUX.2 Klein 9B I2I |
| `image_size` | preset or `{width, height}` | `square_hd` | Ignored for Klein (output matches reference, snapped 32px) |
| `num_inference_steps` | int \| null | `null` → T2I 9, Klein 4 | 1–10 |
| `guidance_scale` | float | `0.0` | 0–20 (T2I); Klein is distilled and uses fixed 1.0 |
| `negative_prompt` | string | `""` | ignored when `guidance_scale=0` |
| `seed` | int\|null | `null` (random) | — |
| `num_images` | int | `1` | 1–4 |
| `output_format` | string | `png` | `png` or `jpeg` |
| `sync_mode` | bool | `false` | `true` returns base64 data URIs instead of file URLs |

### Example: full async flow

```bash
# 1. Submit
RID=$(curl -s -X POST localhost:8100/submit \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a serene mountain lake at dawn","num_inference_steps":4}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['request_id'])")

# 2. Poll until COMPLETED
curl -s localhost:8100/status/$RID

# 3. Fetch result
curl -s localhost:8100/result/$RID | python3 -m json.tool
```

---

## Web UI

The UI (`http://<host>:8100`) provides:

- **Mode switch**: Text to Image (Z-Image Turbo) / Image to Image (FLUX.2 Klein 9B badge, HF page link)
- **Prompt** textarea with example chips and `Cmd/Ctrl+Enter` shortcut
- **Reference image upload** (I2I): dropzone, preview, remove
- **Advanced settings** (collapsible): negative prompt, guidance scale (T2I), seed + randomize
- **Size presets** (T2I): 6 aspect-ratio buttons; I2I output matches reference dims
- **Inference steps** slider (1–10; default 9 T2I, 4 Klein) and **Strength** (now fixed for Klein)
- **Image count** (1–4) and **format** (PNG/JPEG)
- **Generate** button with live elapsed timer and skeleton loading state
- **Result badges**: `Z-Image Turbo` or `FLUX.2 Klein 9B`
- **History strip**: recent thumbnails from `/api/history`, click to open full-size
- **Theme toggle**: dark (default, lavender) / light, persisted in `localStorage`

---

## Notes on MPS + Memory (32 GB)

- Model weights load in **bfloat16** (~19.8 GB) — the model's native dtype, and the numerically stable choice on MPS with torch ≥2.13.
- `float16` on MPS is **unstable at ≥1024×1024**: the transformer diverges to NaN and produces black images. If you override `TORCH_DTYPE=float16`, keep sizes small.
- On a 32 GB M4, the model plus activations fit comfortably; keep `num_images` small (1–2) for large custom sizes to stay well under memory pressure.
- If unimplemented-op errors appear, set `PYTORCH_ENABLE_MPS_FALLBACK=1` (falls back to CPU for those ops).
- MPS generation is slower than a discrete NVIDIA GPU; expect roughly 2–3× longer generation times.

---

## Repo Layout

```
zimage_inference/
├── app.py                  # ZStudio facade: ZImageApp (T2I) + Flux2KleinApp (I2I 9B), Comfy-style swap
├── config.py               # Env-overridable configuration (MPS device, dtype, Klein 9B)
├── server.py               # FastAPI app: queue, /health models, UI serving, /api/history
├── download_models.py      # Downloads Z-Image-Turbo weights into models/ (resumable)
├── requirements_zimage.txt # Python dependencies (PyTorch macOS build, diffusers, FastAPI)
├── run.py                  # Entry point: starts the FastAPI server
├── .gitignore              # Git exclusions (output/, hf-cache/, .env, __pycache__, .venv)
└── static/
    └── index.html          # Single-page web UI — lavender, mode switch, Klein 9B badge
```

---

## Troubleshooting

**Server startup fails with VAE shape mismatch** (`encoder.conv_out.weight expected [8,...] but got [32,...]`):
The VAE config wasn't found. Ensure `config=MODEL_ID, subfolder="vae"` is passed to `AutoencoderKL.from_single_file` in `app.py` (this loads the Flux-style 16-latent-channel VAE config instead of the SD1.5 default).

**Health returns `503` with a model error:**
Check the terminal log for the full traceback. Common causes: missing model files, wrong `LOCAL_MODELS_DIR` path, or out of memory.

**MPS op errors during inference:**
Export `PYTORCH_ENABLE_MPS_FALLBACK=1` to fall back to CPU for unimplemented Metal ops (slower but functional).

**Cannot reach the UI from another machine:**
- Verify the host port (8100) is open in macOS firewall: System Settings → Network → Firewall, or `sudo pfctl -s nat`
- `172.16.x.x` / `10.x.x.x` are private IPs — not reachable from the public internet
- For external access, use a VPN, port forwarding, or a reverse proxy tunnel

---

## License

This repo is a server wrapper. The Z-Image-Turbo model is © Tongyi-MAI / Alibaba — refer to the [model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) for model licensing terms.