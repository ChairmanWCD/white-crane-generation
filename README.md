# White Crane Generation (macOS / Apple Silicon)

A FAL.ai-style async inference server for **text-to-image** and **image editing**:

- **Default T2I:** MOSS-Image-SFT (MLX 8-bit) + lvladikov 4-step Distill LoRA
- **Optional T2I:** Z-Image Turbo (on-demand worker, internal use)
- **Default i2i:** Ideogram 4.6 MLX Q4 at 4 steps via a local DiffusionBear backend

The same HTTP API, queue, web UI, and result URLs are used for all backends.
Runs natively on Apple Silicon. Tested target: M4, 32 GB RAM.

> The previous MiniMax H3 backend and the Qwen-Image-2.1 test stack were removed.

---

## What changed from the H3 layout

- **Default model:** `moss_sft_4step` instead of `minimax_h3_image_int8`.
- **Optional model:** `z_image_turbo` via the `model=zimage` field.
- **Prompt expansion:** conditional and ephemeral. Detailed prompts are used
  raw. Short prompts (< 25 words) are expanded once by Qwen3.5-9B loaded
  ephemerally via MLX-LM, then the process exits. No resident vLLM is kept.
  `timings.prompt_expanded` reports whether expansion ran.
- **Discord:** image-only. `/generate` works with MOSS only (Z-Image is
  internal via API/UI); `/edit` edits an attached image with Ideogram at
  4 steps. Normal chat is ignored. The former `/doc` command was removed.
- **Editing:** set `model=ideogram` and attach 1–3 reference images. Missing
  `<Picture N>` tokens are auto-prefixed with `Edit <Picture 1>. `.
- **Steps:** MOSS uses a fixed 4-step schedule. `num_inference_steps` is
  accepted for compatibility and only affects Z-Image.
- **Maximum size:** native **1920×1088** (or 1088×1920). Custom sizes must be
  multiples of 32, 256–1920 px, at most 1920×1088 pixels.

Measured on the target M4:

| Backend | 1024×1024 | 1920×1088 |
|---|---:|---:|
| MOSS SFT + 4-step LoRA | ~74–84 s | ~175 s |
| Z-Image Turbo (5 steps) | ~110–130 s generation* | not benchmarked |
| Ideogram 4.6 i2i (4 steps) | ~160 s (1 reference) | not benchmarked |

\* First Z-Image job also pays one-off worker load/warmup (~90 s).

---

## Requirements

| Component | Value |
|-----------|-------|
| Mac | Apple Silicon (M-series), macOS 14+ |
| Memory | 32 GB recommended (MOSS peak ~7–9 GB per job) |
| Disk | ~14 GB MOSS MLX weights + ~19 GB Z-Image weights if retained |
| Python | 3.11+ |

---

## Setup

### 1. Install the MOSS runtime

```bash
cd ~/Documents/Sandbox/White_Crane_Generation
/Users/agent/.local/bin/python3.11 -m venv .venv-moss
./.venv-moss/bin/python -m pip install --upgrade pip
./.venv-moss/bin/python -m pip install moss-image-mlx mlx-lm
```

### 2. Fetch the MOSS LoRA

```bash
mkdir -p models-moss/lora
./.venv-moss/bin/hf download lvladikov/MOSS-SFT-Distill-4step-LoRA \
  moss_sft_4step_rank_64_lora.safetensors \
  --local-dir models-moss/lora
```

The MOSS MLX 8-bit tier (`VisualInference/MOSS-Image-SFT-MLX-8bit`, ~14 GB)
downloads automatically into the Hugging Face cache on first use. The layout
expected under `models-moss/lora/` is:

```
moss_sft_4step_rank_64_lora.safetensors
```

Z-Image weights, if used, remain the local safetensors layout under the
sibling `../models/` directory (see `legacy/pre-h3-20261207/` for the original
server code).

### 3. Start the server

The server runs in `.venv`. The launchd job `com.whitecrane.generation`
starts it automatically; to manage it manually:

```bash
launchctl bootout gui/$(id -u)/com.whitecrane.generation
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.whitecrane.generation.plist
```

Or in a terminal:

```bash
.venv/bin/python run.py
```

Verify health:

```bash
curl -s localhost:8100/health
# {"status":"ok","models":{"moss_sft_4step":true,"z_image_turbo":false}}
```

UI: `http://localhost:8100` (or `http://<host-ip>:8100` on the LAN).
Swagger docs: `/docs`.

### 4. Stop the server

`Ctrl+C`, or `launchctl bootout gui/$(id -u)/com.whitecrane.generation`.

---

## Configuration

All settings are env-var overridable.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8100` | Server port |
| `IMAGE_TIMEOUT_SECONDS` | `900` | Per-image timeout; whole process group is terminated |
| `IMAGE_MAX_DIM` | `1920` | Maximum width/height |
| `IMAGE_MAX_PIXELS` | `2088960` | Maximum area (1920×1088) |
| `IMAGE_STALE_TMP_SECONDS` | `1800` | Age threshold for cleaning leaked stage temp dirs |
| `MOSS_PYTHON` | `./.venv-moss/bin/python` | MOSS/expander worker interpreter |
| `MOSS_MODEL_TIER` | `8bit` | MLX tier (`8bit` or `compact`) |
| `MOSS_LORA_PATH` | `./models-moss/lora/...safetensors` | 4-step LoRA path |
| `ZIMAGE_PYTHON` | `./.venv/bin/python` | Z-Image worker interpreter |
| `ZIMAGE_IDLE_SECONDS` | `300` | Idle time before the Z worker is stopped |
| `ZIMAGE_STARTUP_TIMEOUT` | `300` | Z worker load timeout |
| `EXPANDER_ENABLED` | `1` | Enable ephemeral expansion for short MOSS prompts |
| `EXPANDER_MODEL` | `mlx-community/Qwen3.5-9B-MLX-8bit` | Expansion model (HF cache) |
| `EXPANDER_MAX_TOKENS` | `700` | Max expansion tokens |
| `EXPANDER_TIMEOUT` | `180` | Expansion subprocess timeout |
| `EXPANDER_MAX_WORDS` | `25` | Prompts shorter than this many words are expanded |
| `IDEOGRAM_BASE_URL` | `http://127.0.0.1:8001` | DiffusionBear backend URL |
| `IDEOGRAM_BACKEND_DIR` | `../ideogram-test/DiffusionBear/backend` | DiffusionBear checkout |
| `IDEOGRAM_PYTHON` | `../ideogram-test/DiffusionBear/venv/bin/python` | Backend interpreter |
| `IDEOGRAM_STEPS` | `4` | Fixed Ideogram i2i step count |
| `IDEOGRAM_MAX_REFERENCES` | `3` | Maximum reference images |
| `IDEOGRAM_IDLE_SECONDS` | `300` | Idle time before the owned backend is stopped |
| `MAX_QUEUE_SIZE` | `100` | Queued-job limit before HTTP 429 |
| `MAX_RETRIES` | `2` | Retries per job |
| `JOB_TTL_SECONDS` | `3600` | Result retention |
| `BASE_URL` / `HOST_IP` / `PUBLIC_PORT` | auto | Result URL construction |

Legacy Z-Image settings (`DEVICE`, `TORCH_DTYPE`, `ZIMAGE_LOAD_MODE`,
`LOCAL_MODELS_DIR`) remain in `config.py` for the Z-Image worker.

---

## API Reference

Base URL: `http://<host>:8100`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health and backend flags |
| `POST` | `/generate` | Synchronous generation (single connection) |
| `POST` | `/submit` | Queue a job → `request_id` + status/result URLs |
| `GET` | `/status/{request_id}` | Poll status |
| `GET` | `/result/{request_id}` | Fetch result when `COMPLETED` |
| `POST` | `/cancel/{request_id}` | Cancel a queued job |
| `GET` | `/api/history` | Recent output images (max 20) |
| `GET` | `/output/{filename}` | Static image file |
| `GET` | `/docs` | Swagger UI |

### Submit parameters

```json
{
  "prompt": "a red panda reading a book, watercolor",
  "model": "moss",
  "image_size": "square_hd",
  "num_images": 1,
  "seed": 42,
  "output_format": "png"
}
```

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `prompt` | string | required | Detailed prompts work best; short MOSS prompts are auto-expanded |
| `model` | `moss` \| `zimage` \| `ideogram` | `moss` | Backend (`ideogram` = i2i, requires references) |
| `image_size` | preset or `{width,height}` | `square_hd` | Presets: `square_hd`, `square`, `portrait_4_3`, `portrait_16_9`, `landscape_4_3`, `landscape_16_9`, `landscape_1080p` (1920×1088), `portrait_1080p` (1088×1920) |
| `num_inference_steps` | int \| null | `null` | Z-Image only (default 9); ignored by MOSS (fixed 4) |
| `guidance_scale` | float | `0.0` | Accepted, ignored by both backends |
| `negative_prompt` | string | `""` | Accepted, ignored |
| `seed` | int\|null | random | Nonnegative integer |
| `references` | string[] | `[]` | Ideogram only: 1–3 data URIs or http(s) URLs, ordered as `<Picture 1>`… |
| `num_images` | int | `1` | 1–4; generated sequentially |
| `output_format` | string | `png` | `png` or `jpeg` |
| `sync_mode` | bool | `false` | `true` returns base64 data URIs |

The web UI exposes three sizes — **Square** (1024², default), **Portrait**
(1088×1920) and **Landscape** (1920×1088) — plus a model choice
(MOSS/Z-Image/Ideogram) and a reference upload shown for Ideogram.
Discord `/generate` is MOSS-only; Discord `/edit` always uses Ideogram.

Result payload: `images` (`url`/`base64_data`, `width`, `height`,
`content_type`), `seed`, `prompt`, `model` (`moss_sft_4step`,
`z_image_turbo`, or `ideogram_4_6_q4`), and `timings`
(`generation_seconds`, `num_images`, `num_inference_steps`,
`prompt_expanded`, `reference_count`, `ideogram_steps` when applicable).

Example async flow:

```bash
RID=$(curl -s -X POST localhost:8100/submit \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a serene mountain lake at dawn","image_size":"landscape_1080p"}' \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['request_id'])")
curl -s localhost:8100/status/$RID
curl -s localhost:8100/result/$RID | python3 -m json.tool
```

---

## Notes on memory and the expander

- Jobs run **one at a time** in subprocesses/workers, so peak memory is the
  largest single backend, not the sum of backends.
- MOSS jobs use staged MLX loading (~7–9 GB peak). The ephemeral expander
  loads Qwen3.5-9B only for short prompts and exits before generation starts.
- The Z-Image worker loads once and stays resident until `ZIMAGE_IDLE_SECONDS`
  of inactivity or server shutdown.
- No resident LLM server is required. The former vLLM launchd job
  (`ai.vllm.qwen35`) is stopped and disabled; Discord normal chat is therefore
  unavailable by design (image-only mode).
- Process-group termination on timeout prevents leaked MLX stage children.
  Stale stage temp dirs are cleaned at startup and job start.

### Restoring the previous layout

The H3 layout is preserved in git history. The pre-H3 Z-Image server files
are in `legacy/pre-h3-20261207/`. To restore local chat, re-enable vLLM:

```bash
launchctl enable gui/$(id -u)/ai.vllm.qwen35
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.vllm.qwen35.plist
```

---

## Sample Images

Four outputs from the default MOSS-Image-SFT + 4-step LoRA backend (1024² and
1920×1088). Full-size files: `docs/samples/`.

| | |
|---|---|
| ![Sonic CD jewel case](docs/samples/sonic-cd-case.png) | ![Dark analytics dashboard](docs/samples/analytics-dashboard.png) |
| **Sonic the Hedgehog CD case** — 1024×1024 product photography with legible title text. | **Analytics dashboard** — 1920×1088 isometric dark-mode UI render on stacked stone blocks. |
| ![Architect, black and white vector](docs/samples/architect-vector.png) | ![Birthday celebration in a classroom](docs/samples/birthday-classroom.png) |
| **Architect** — 1024×1024 flat black-and-white vector illustration. | **Birthday classroom** — 1024×1024 warm photorealistic scene of a teacher and children with a cake. |

---

## Repo Layout

```
White_Crane_Generation/
├── app.py               # Input/Output models, presets, response builder
├── config.py            # Env-overridable configuration
├── moss_backend.py      # MossStudio: subprocess dispatch to moss_worker.py
├── ideogram_backend.py  # IdeogramStudio: DiffusionBear API client (i2i)
├── moss_worker.py       # MOSS pipeline runner (run in .venv-moss)
├── zimage_backend.py    # ZStudio: on-demand persistent worker manager
├── zimage_worker.py     # Long-lived Z-Image worker (run in .venv)
├── expander.py          # Conditional ephemeral prompt expansion
├── expander_worker.py   # MLX-LM expansion worker (run in .venv-moss)
├── _proc.py             # Process-group termination + stale temp cleanup
├── server.py            # FastAPI app: queue, /health, UI, /api/history
├── run.py               # Entry point
├── models-moss/         # MOSS LoRA (gitignored)
├── .venv-moss/          # MOSS + MLX-LM runtime (gitignored)
├── .venv/               # HTTP server + Z-Image runtime (gitignored)
├── legacy/              # Backups of the pre-H3 server files
├── docs/samples/        # Sample outputs from the MOSS backend
├── docs/workflows/      # Reference ComfyUI workflow + notes
└── static/index.html    # Web UI
```

---

## License

- MOSS-Image and the lvladikov LoRA: Apache-2.0.
- Z-Image Turbo: Apache-2.0 (Tongyi-MAI).
- Qwen3.5 weights used by the ephemeral expander: Apache-2.0.

See `docs/workflows/README.md` for the community ComfyUI workflow that
inspired the prompt-expander work.
