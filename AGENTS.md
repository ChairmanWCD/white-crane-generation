# Agent guide — White Crane Generation

This repository is the local text-to-image server used by the Hermes Discord
bot's `/generate` command. Read this file before making changes.

## What it is

A FastAPI "FAL.ai-style" async queue service on port **8100**. The HTTP shell
runs in `.venv`; generation is delegated to subprocess workers so MLX/torch
memory is released between jobs:

- **Default T2I:** MOSS-Image-SFT (MLX 8-bit) + lvladikov 4-step LoRA in
  `.venv-moss` (~74 s at 1024², ~175 s at 1920×1088, ~7–9 GB peak).
- **Optional T2I:** Z-Image Turbo via an on-demand persistent worker in
  `.venv` (manual `model=zimage`; stopped after `ZIMAGE_IDLE_SECONDS`).
- **I2I:** Ideogram 4.6 MLX Q4 at a fixed 4 steps via a local DiffusionBear
  backend (`model=ideogram`, 1–3 references). References with any other model
  are rejected with HTTP 422.
- **Prompt expansion:** MOSS only, short prompts only (< `EXPANDER_MAX_WORDS`,
  default 25). Expansion runs Qwen3.5-9B ephemerally via MLX-LM and exits;
  there is **no resident vLLM**. Detailed prompts and Z-Image jobs use the raw
  prompt. Failures fall back to raw. `timings.prompt_expanded` reports it.
- **Max output:** 1920×1088 or 1088×1920. No 4K.
- **Timeouts:** subprocess workers run in their own sessions; timeouts kill
  the whole process group (`_proc.terminate_process_group`) so MLX stage
  children cannot leak. Stale stage temp dirs are cleaned at startup/job start.

## Layout

| Path | Role |
|------|------|
| `server.py` | FastAPI app: lifespan, job queue, backend dispatch, endpoints |
| `moss_backend.py` | `MossStudio`: subprocess dispatch to `moss_worker.py` |
| `ideogram_backend.py` | `IdeogramStudio`: DiffusionBear REST client for i2i |
| `moss_worker.py` | MOSS pipeline runner (run in `.venv-moss`) |
| `zimage_backend.py` | `ZStudio`: on-demand persistent Z-Image worker manager |
| `zimage_worker.py` | Long-lived Z-Image worker (run in `.venv`) |
| `expander.py` / `expander_worker.py` | Conditional ephemeral Qwen expansion |
| `_proc.py` | Process-group termination + stale temp cleanup |
| `app.py` | Pydantic `Input`/`Output`, size presets, `build_output()`, legacy `ZImageApp` |
| `config.py` | Env-overridable settings |
| `run.py` | Entry point |
| `static/index.html` | Web UI (model + size selectors) |
| `README.md` | Full setup, config and API reference |
| `AGENTS.md` | This file |
| `legacy/pre-h3-20261207/` | Backups of the pre-H3 (Z-Image) server files — do not delete |
| `docs/workflows/` | Reference ComfyUI workflow JSON + notes (read-only reference) |
| `models-moss/`, `.venv/`, `.venv-moss/`, `logs/`, `output/` | Runtime data, gitignored |

The sibling `../models/` Z-Image weights are retained for the Z backup
backend. Do not remove them without explicit instruction.

## Running and verifying

```bash
cd /Users/agent/Documents/Sandbox/White_Crane_Generation

# Check health
curl -s localhost:8100/health
# {"status":"ok","models":{"moss_sft_4step":true,"z_image_turbo":false}}

# Service control (launchd, KeepAlive=true)
launchctl bootout gui/$(id -u)/com.whitecrane.generation
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.whitecrane.generation.plist

# End-to-end API smoke test (submit -> poll -> result -> download)
RID=$(curl -s -X POST localhost:8100/submit -H 'Content-Type: application/json' \
  -d '{"prompt":"a red panda reading a book","image_size":"square_hd"}' \
  | python3 -c 'import json,sys;print(json.load(sys.stdin)["request_id"])')
curl -s localhost:8100/status/$RID
curl -s localhost:8100/result/$RID
```

`MOSS_*`, `EXPANDER_*`, `ZIMAGE_*`, `IMAGE_*` etc. are env-overridable; see
`config.py` and the README.

## System context

- Machine: M4 Mac mini, 32 GB, macOS 27.
- `com.whitecrane.generation` runs this server; it is enabled.
- `ai.vllm.qwen35` is **stopped and disabled**. There is no resident LLM.
  Prompt expansion loads Qwen3.5-9B ephemerally via MLX-LM (HF-cache weights).
- Discord is **image-only**: `/generate` is MOSS-only (sizes
  square/portrait/landscape; Z-Image is internal via API/UI only), and
  `/edit` always routes to Ideogram. Normal chat messages are ignored by
  adapter patch. The patched adapter lives outside this repo at
  `~/.hermes/hermes-agent/plugins/platforms/discord/adapter.py` (image-only
  guard via `DISCORD_IMAGE_ONLY=1` in the gateway plist) and may be
  overwritten by `hermes update`.
- To restore chat: re-enable/bootstrap `ai.vllm.qwen35` and set
  `DISCORD_IMAGE_ONLY=0` in the gateway plist, then restart the gateway.

## Rules for agents

1. **Keep the HTTP contract stable.** `/submit`, `/status/{id}`, `/result/{id}`,
   `/cancel/{id}`, `/generate`, `/health`, `/output/*`, `/api/history` and their
   response shapes must not change — Hermes depends on them. Additive changes
   (new presets, new fields) are fine.
2. **Never commit large artifacts.** `models-moss/`, `.venv*/`, `logs/`,
   `output/`, `*.safetensors`, `*.part` and `.env` are gitignored. `legacy/.env`
   contains an old HF token — never add or print it.
3. **Do not delete `legacy/` backups** or the sibling `../models/` Z-Image
   weights; they are the rollback path for the Z backend.
4. **One job at a time.** The queue is single-worker by design. Do not add
   concurrent generation without an explicit memory plan.
5. **Respect model licenses.** MOSS/Z-Image/Qwen expander weights are
   Apache-2.0; Ideogram is non-commercial — local personal use only unless
   separately authorized.
6. **Validate after changes** with `/health`, the submit→result flow, and a
   memory check (`vm_stat` / `memory_pressure`) during a 1920×1088 job.

## Rollback

The previous H3 layout is preserved in git history. For a Z-Image-only server:

```bash
launchctl bootout gui/$(id -u)/com.whitecrane.generation
cp legacy/pre-h3-20261207/* .
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.whitecrane.generation.plist
launchctl enable gui/$(id -u)/ai.vllm.qwen35
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/ai.vllm.qwen35.plist
```
