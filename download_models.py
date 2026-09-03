"""Download the Z-Image-Turbo model weights into the layout app.py expects.

Downloads single-file exports from Comfy-Org/z_image_turbo (~20.7 GB total):

  diffusion_models/z_image_turbo_bf16.safetensors   (~12.3 GB)  transformer
  text_encoders/qwen_3_4b.safetensors               (~8.0 GB)   text encoder
  vae/ae.safetensors                                (~0.3 GB)   VAE

Resumable and idempotent — safe to re-run after an interruption.

Usage:
    python download_models.py
"""

import os
import shutil

from huggingface_hub import hf_hub_download

import config

REPO_ID = "Comfy-Org/z_image_turbo"

FILES = {
    "split_files/diffusion_models/z_image_turbo_bf16.safetensors": "diffusion_models/z_image_turbo_bf16.safetensors",
    "split_files/text_encoders/qwen_3_4b.safetensors": "text_encoders/qwen_3_4b.safetensors",
    "split_files/vae/ae.safetensors": "vae/ae.safetensors",
}


def main():
    models_dir = config.LOCAL_MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)
    print(f"Downloading model weights into: {models_dir}\n")

    for source_path, dest_rel in FILES.items():
        dest = os.path.join(models_dir, dest_rel)
        if os.path.exists(dest):
            print(f"[skip] already present: {dest}")
            continue

        print(f"Downloading {source_path} ...")
        local = hf_hub_download(
            repo_id=REPO_ID,
            filename=source_path,
            local_dir=models_dir,
            token=os.environ.get("HF_TOKEN") or None,
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(local, dest)
        print(f"  -> {dest} ({os.path.getsize(dest) / 1e9:.1f} GB)")

    split_root = os.path.join(models_dir, "split_files")
    if os.path.isdir(split_root):
        shutil.rmtree(split_root, ignore_errors=True)

    print(f"\nDone. Model files ready at: {models_dir}")


if __name__ == "__main__":
    main()