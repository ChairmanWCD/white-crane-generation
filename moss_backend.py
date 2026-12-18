"""MOSS-Image-SFT backend: one MLX subprocess per job in .venv-moss."""

import json
import logging
import os
import subprocess
import time
import uuid

from PIL import Image

import config
from _proc import cleanup_stale_tmpdirs, terminate_process_group
from app import Input, Output, build_output, resolve_image_size
from expander import maybe_expand_prompt

logger = logging.getLogger("moss.backend")

MOSS_MODEL_NAME = "moss_sft_4step"
MOSS_SIGMA_STEPS = 4


class MossStudio:
    def setup(self):
        if not os.path.isfile(config.MOSS_PYTHON):
            raise FileNotFoundError(
                f"MOSS python not found at {config.MOSS_PYTHON}. "
                "Create .venv-moss and install moss-image-mlx + mlx-lm."
            )
        if not os.path.isfile(config.MOSS_WORKER_SCRIPT):
            raise FileNotFoundError(f"MOSS worker not found: {config.MOSS_WORKER_SCRIPT}")
        if not os.path.isfile(config.MOSS_LORA_PATH):
            raise FileNotFoundError(
                f"MOSS 4-step LoRA not found at {config.MOSS_LORA_PATH}. "
                "Copy moss_sft_4step_rank_64_lora.safetensors from "
                "lvladikov/MOSS-SFT-Distill-4step-LoRA into models-moss/lora/."
            )
        cleanup_stale_tmpdirs(("h3-image-mlx-",), config.IMAGE_STALE_TMP_SECONDS)
        logger.info(
            "MOSS backend ready (tier=%s, lora=%s)",
            config.MOSS_MODEL_TIER,
            os.path.basename(config.MOSS_LORA_PATH),
        )

    def generate(self, input: Input) -> Output:
        prompt, prompt_expanded = maybe_expand_prompt(input.prompt)
        width, height = resolve_image_size(input.image_size)
        if width % 16 or height % 16:
            raise ValueError("MOSS requires width/height multiples of 16")
        seed = input.seed if input.seed is not None and input.seed >= 0 else int(time.time()) % (2**31)

        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        token = uuid.uuid4().hex
        output_path = os.path.join(config.OUTPUT_DIR, f".moss-{token}.png")
        sidecar_path = os.path.join(config.OUTPUT_DIR, f".moss-{token}.json")
        request_path = os.path.join(config.OUTPUT_DIR, f".moss-{token}-req.json")
        t0 = time.time()
        try:
            with open(request_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "prompt": prompt,
                        "output_path": output_path,
                        "width": width,
                        "height": height,
                        "seed": seed,
                        "lora_path": config.MOSS_LORA_PATH,
                        "model_tier": config.MOSS_MODEL_TIER,
                    },
                    fh,
                )
            logger.info(
                "MOSS generating: prompt=%r size=%dx%d seed=%d expanded=%s",
                prompt[:80], width, height, seed, prompt_expanded,
            )
            proc = subprocess.Popen(
                [config.MOSS_PYTHON, config.MOSS_WORKER_SCRIPT, "--request", request_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                _, stderr = proc.communicate(timeout=config.IMAGE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                terminate_process_group(proc)
                raise RuntimeError(
                    f"MOSS generation timed out after {config.IMAGE_TIMEOUT_SECONDS}s"
                ) from exc
            if proc.returncode != 0 or not os.path.isfile(output_path):
                detail = (stderr or "").strip()[-2000:]
                raise RuntimeError(f"moss worker failed: {detail}")
            with Image.open(output_path) as generated:
                generated.load()
                images = [generated.convert("RGB")]
        finally:
            for path in (output_path, sidecar_path, request_path):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass

        gen_time = time.time() - t0
        logger.info("MOSS generation complete in %.1fs", gen_time)
        result = build_output(
            images, seed, gen_time, input, MOSS_SIGMA_STEPS, model=MOSS_MODEL_NAME
        )
        result.timings["prompt_expanded"] = prompt_expanded
        result.timings["reference_count"] = 0
        return result

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)

    def close(self):
        pass
