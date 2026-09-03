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

KLEIN_MODEL_ID = os.environ.get("KLEIN_MODEL_ID", "black-forest-labs/FLUX.2-klein-9B")
KLEIN_DEFAULT_STEPS = 4
KLEIN_MAX_STEPS = 4
KLEIN_SIZE_SNAP = 32
KLEIN_MIN_SIZE = 256
KLEIN_MAX_SIZE = 2048
KLEIN_CACHE_DIR = os.environ.get("KLEIN_CACHE_DIR", os.path.join(_REPO_DIR, "hf-cache"))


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