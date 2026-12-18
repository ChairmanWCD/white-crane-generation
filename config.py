import os

import torch

_REPO_DIR = os.path.dirname(os.path.abspath(__file__))

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8100"))
PUBLIC_PORT = int(os.environ.get("PUBLIC_PORT", str(PORT)))

LOAD_MODE = os.environ.get("ZIMAGE_LOAD_MODE", "local")

MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"

LOCAL_MODELS_DIR = os.environ.get(
    "LOCAL_MODELS_DIR", os.path.abspath(os.path.join(_REPO_DIR, "..", "models"))
)
LOCAL_TRANSFORMER_PATH = os.path.join(
    LOCAL_MODELS_DIR, "diffusion_models", "z_image_turbo_bf16.safetensors"
)
LOCAL_VAE_PATH = os.path.join(LOCAL_MODELS_DIR, "vae", "ae.safetensors")
LOCAL_TEXT_ENCODER_PATH = os.path.join(
    LOCAL_MODELS_DIR, "text_encoders", "qwen_3_4b.safetensors"
)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join(_REPO_DIR, "output"))
TORCH_DTYPE = os.environ.get("TORCH_DTYPE", "bfloat16")


def _default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = os.environ.get("DEVICE", _default_device())
DTYPE = getattr(torch, TORCH_DTYPE, torch.float16)

MAX_QUEUE_SIZE = int(os.environ.get("MAX_QUEUE_SIZE", "100"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "2"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))


def _detect_lan_ip() -> str:
    import socket

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return ""

HOST_IP = os.environ.get("HOST_IP", "")
BASE_URL = os.environ.get(
    "BASE_URL", f"http://{HOST_IP or _detect_lan_ip() or 'localhost'}:{PUBLIC_PORT}"
)

# ── Text-to-image backends ─────────────────────────────────────────────────
# Default: MOSS-Image-SFT (MLX 8-bit) + lvladikov 4-step LoRA, run in a
# subprocess from .venv-moss so MLX memory is released after each job.
# Optional: Z-Image Turbo via an on-demand persistent worker (.venv).
IMAGE_TIMEOUT_SECONDS = int(os.environ.get("IMAGE_TIMEOUT_SECONDS", "900"))
IMAGE_MAX_DIM = int(os.environ.get("IMAGE_MAX_DIM", "1920"))
IMAGE_MAX_PIXELS = int(os.environ.get("IMAGE_MAX_PIXELS", str(1920 * 1088)))
IMAGE_STALE_TMP_SECONDS = int(os.environ.get("IMAGE_STALE_TMP_SECONDS", "1800"))

MOSS_PYTHON = os.environ.get(
    "MOSS_PYTHON", os.path.join(_REPO_DIR, ".venv-moss", "bin", "python")
)
MOSS_WORKER_SCRIPT = os.environ.get(
    "MOSS_WORKER_SCRIPT", os.path.join(_REPO_DIR, "moss_worker.py")
)
MOSS_MODEL_TIER = os.environ.get("MOSS_MODEL_TIER", "8bit")
MOSS_LORA_PATH = os.environ.get(
    "MOSS_LORA_PATH",
    os.path.join(
        _REPO_DIR, "models-moss", "lora", "moss_sft_4step_rank_64_lora.safetensors"
    ),
)

ZIMAGE_PYTHON = os.environ.get(
    "ZIMAGE_PYTHON", os.path.join(_REPO_DIR, ".venv", "bin", "python")
)
ZIMAGE_WORKER_SCRIPT = os.environ.get(
    "ZIMAGE_WORKER_SCRIPT", os.path.join(_REPO_DIR, "zimage_worker.py")
)
ZIMAGE_IDLE_SECONDS = int(os.environ.get("ZIMAGE_IDLE_SECONDS", "300"))
ZIMAGE_STARTUP_TIMEOUT = int(os.environ.get("ZIMAGE_STARTUP_TIMEOUT", "300"))

# Conditional prompt expansion for short MOSS prompts only. Runs Qwen3.5-9B
# ephemerally via MLX-LM (same cached weights formerly served by vLLM);
# detailed prompts and Z-Image jobs use the raw prompt.
EXPANDER_ENABLED = os.environ.get("EXPANDER_ENABLED", "1").strip().lower() in (
    "1", "true", "yes", "on"
)
EXPANDER_PYTHON = os.environ.get("EXPANDER_PYTHON", MOSS_PYTHON)
EXPANDER_WORKER_SCRIPT = os.environ.get(
    "EXPANDER_WORKER_SCRIPT", os.path.join(_REPO_DIR, "expander_worker.py")
)
EXPANDER_MODEL = os.environ.get(
    "EXPANDER_MODEL", "mlx-community/Qwen3.5-9B-MLX-8bit"
)
EXPANDER_MAX_TOKENS = int(os.environ.get("EXPANDER_MAX_TOKENS", "700"))
EXPANDER_TIMEOUT = int(os.environ.get("EXPANDER_TIMEOUT", "180"))
EXPANDER_MAX_WORDS = int(os.environ.get("EXPANDER_MAX_WORDS", "25"))

# Ideogram 4.6 i2i backend via a local DiffusionBear backend service.
IDEOGRAM_BASE_URL = os.environ.get("IDEOGRAM_BASE_URL", "http://127.0.0.1:8001")
IDEOGRAM_BACKEND_DIR = os.environ.get(
    "IDEOGRAM_BACKEND_DIR",
    os.path.normpath(
        os.path.join(_REPO_DIR, "..", "ideogram-test", "DiffusionBear", "backend")
    ),
)
IDEOGRAM_PYTHON = os.environ.get(
    "IDEOGRAM_PYTHON",
    os.path.normpath(
        os.path.join(
            _REPO_DIR, "..", "ideogram-test", "DiffusionBear", "venv", "bin", "python"
        )
    ),
)
IDEOGRAM_UPLOADS_DIR = os.environ.get(
    "IDEOGRAM_UPLOADS_DIR", os.path.join(IDEOGRAM_BACKEND_DIR, "data", "uploads")
)
IDEOGRAM_MODEL_ID = os.environ.get("IDEOGRAM_MODEL_ID", "ideogram-4.6-dev-fp8")
IDEOGRAM_STEPS = int(os.environ.get("IDEOGRAM_STEPS", "4"))
IDEOGRAM_MAX_REFERENCES = int(os.environ.get("IDEOGRAM_MAX_REFERENCES", "3"))
IDEOGRAM_MAX_BYTES = int(os.environ.get("IDEOGRAM_MAX_BYTES", "25000000"))
IDEOGRAM_MAX_PIXELS = int(os.environ.get("IDEOGRAM_MAX_PIXELS", "64000000"))
IDEOGRAM_DOWNLOAD_TIMEOUT = int(os.environ.get("IDEOGRAM_DOWNLOAD_TIMEOUT", "30"))
IDEOGRAM_STARTUP_TIMEOUT = int(os.environ.get("IDEOGRAM_STARTUP_TIMEOUT", "60"))
IDEOGRAM_IDLE_SECONDS = int(os.environ.get("IDEOGRAM_IDLE_SECONDS", "300"))