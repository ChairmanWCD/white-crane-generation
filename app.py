import os
import time
import uuid
import base64
import logging
from enum import Enum
from typing import Optional, List, Union

from pydantic import BaseModel, Field

import config

logger = logging.getLogger("zimage.app")


class ImageSizePreset(str, Enum):
    square_hd = "square_hd"
    square = "square"
    portrait_4_3 = "portrait_4_3"
    portrait_16_9 = "portrait_16_9"
    landscape_4_3 = "landscape_4_3"
    landscape_16_9 = "landscape_16_9"


IMAGE_SIZE_PRESETS = {
    ImageSizePreset.square_hd: (1024, 1024),
    ImageSizePreset.square: (1024, 1024),
    ImageSizePreset.portrait_4_3: (896, 1152),
    ImageSizePreset.portrait_16_9: (768, 1344),
    ImageSizePreset.landscape_4_3: (1152, 896),
    ImageSizePreset.landscape_16_9: (1344, 768),
}


class CustomImageSize(BaseModel):
    width: int = Field(ge=512, le=2048)
    height: int = Field(ge=512, le=2048)


class Input(BaseModel):
    prompt: str = Field(description="Text prompt for image generation")
    image: Optional[str] = Field(
        default=None,
        description="Reference image as base64 data URI; when set uses FLUX.2 Klein image-to-image",
    )
    image_size: Union[ImageSizePreset, CustomImageSize] = Field(
        default=ImageSizePreset.square_hd,
        description="Image size preset or custom {width, height} (ignored for Klein; output matches reference)",
    )
    num_inference_steps: Optional[int] = Field(default=None, ge=1, le=10)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=20.0)
    negative_prompt: str = Field(
        default="", description="Negative prompt (ignored when guidance_scale=0)"
    )
    seed: Optional[int] = None
    num_images: int = Field(default=1, ge=1, le=4)
    output_format: str = Field(default="png", pattern="^(png|jpeg)$")
    sync_mode: bool = Field(
        default=False, description="Return base64 data URIs instead of file URLs"
    )
    enable_safety_checker: bool = Field(
        default=True,
        description="Z-Image has no built-in safety checker; kept for API compatibility",
    )


class OutputImage(BaseModel):
    url: Optional[str] = None
    base64_data: Optional[str] = None
    width: int
    height: int
    content_type: str


class Output(BaseModel):
    images: List[OutputImage]
    seed: int
    prompt: str
    timings: dict
    model: str = Field(default="z_image_turbo", description="Model that generated the image")


def _decode_data_uri(uri: str):
    from PIL import Image as PILImage
    from io import BytesIO

    prefix, _, payload = uri.partition(",")
    if not prefix.startswith("data:image/") or ";base64" not in prefix:
        raise ValueError("image must be a base64 data URI, e.g. data:image/png;base64,...")
    return PILImage.open(BytesIO(base64.b64decode(payload))).convert("RGB")


def build_output(images, seed, gen_time, input, steps, model="z_image_turbo"):
    output_images = []
    for i, img in enumerate(images):
        filename = f"{uuid.uuid4().hex}_batch_{i}.{input.output_format}"
        filepath = os.path.join(config.OUTPUT_DIR, filename)
        img.save(filepath, format=input.output_format.upper())

        if input.sync_mode:
            with open(filepath, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            data_uri = f"data:image/{input.output_format};base64,{data}"
            output_images.append(
                OutputImage(
                    base64_data=data_uri,
                    width=images[0].width,
                    height=images[0].height,
                    content_type=f"image/{input.output_format}",
                )
            )
        else:
            url = f"{config.BASE_URL}/output/{filename}"
            output_images.append(
                OutputImage(
                    url=url,
                    width=images[0].width,
                    height=images[0].height,
                    content_type=f"image/{input.output_format}",
                )
            )

    return Output(
        images=output_images,
        seed=seed,
        prompt=input.prompt,
        timings={
            "generation_seconds": round(gen_time, 2),
            "num_images": input.num_images,
            "num_inference_steps": steps,
        },
        model=model,
    )


def _snap_size(value: int) -> int:
    snapped = round(value / config.KLEIN_SIZE_SNAP) * config.KLEIN_SIZE_SNAP
    return max(config.KLEIN_MIN_SIZE, min(config.KLEIN_MAX_SIZE, snapped))


class ZImageApp:
    """Z-Image Turbo text-to-image (MPS)."""

    machine_type = "Apple-Silicon-MPS"

    def __init__(self):
        self.pipe = None
        self.warm = False

    def setup(self):
        logger.info("Loading Z-Image-Turbo pipeline (mode=%s)...", config.LOAD_MODE)
        t0 = time.time()

        if config.LOAD_MODE == "local":
            self._load_local()
        else:
            self._load_hf()

        logger.info("Pipeline loaded in %.1fs", time.time() - t0)

        logger.info("Running warmup inference (t2i)...")
        t0 = time.time()
        self.pipe(
            prompt="a cat sitting on a windowsill",
            num_inference_steps=2,
            guidance_scale=0.0,
            height=512,
            width=512,
            num_images_per_prompt=1,
        )
        logger.info("Warmup t2i complete in %.1fs", time.time() - t0)
        self.warm = True

    def _load_hf(self):
        from diffusers import ZImagePipeline

        self.pipe = ZImagePipeline.from_pretrained(
            config.MODEL_ID,
            torch_dtype=config.DTYPE,
        ).to(config.DEVICE)

    def _load_local(self):
        from diffusers import (
            ZImagePipeline,
            ZImageTransformer2DModel,
            AutoencoderKL,
            FlowMatchEulerDiscreteScheduler,
        )
        from safetensors.torch import load_file

        missing = [
            f"{name}: {path}"
            for name, path in (
                ("transformer", config.LOCAL_TRANSFORMER_PATH),
                ("VAE", config.LOCAL_VAE_PATH),
                ("text encoder", config.LOCAL_TEXT_ENCODER_PATH),
            )
            if not os.path.exists(path)
        ]
        if missing:
            raise FileNotFoundError(
                "Missing local model file(s). Run `python download_models.py` first.\n  "
                + "\n  ".join(missing)
            )

        logger.info("Loading transformer from %s", config.LOCAL_TRANSFORMER_PATH)
        transformer = ZImageTransformer2DModel.from_single_file(
            config.LOCAL_TRANSFORMER_PATH,
            torch_dtype=config.DTYPE,
        )

        logger.info("Loading VAE from %s", config.LOCAL_VAE_PATH)
        vae = AutoencoderKL.from_single_file(
            config.LOCAL_VAE_PATH,
            config=config.MODEL_ID,
            subfolder="vae",
            torch_dtype=config.DTYPE,
        )

        logger.info("Loading text encoder from local %s", config.LOCAL_TEXT_ENCODER_PATH)
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        te_config = AutoConfig.from_pretrained(
            config.MODEL_ID, subfolder="text_encoder"
        )
        text_encoder = AutoModelForCausalLM.from_config(
            te_config, torch_dtype=config.DTYPE
        )
        state_dict = load_file(config.LOCAL_TEXT_ENCODER_PATH)
        missing, unexpected = text_encoder.load_state_dict(state_dict, strict=False)
        if missing:
            logger.info("Text encoder missing keys (expected): %s", missing)
        if unexpected:
            logger.warning("Text encoder unexpected keys: %s", unexpected)

        logger.info("Loading tokenizer from HuggingFace (small download)...")
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_ID, subfolder="tokenizer"
        )

        logger.info("Loading scheduler config from HuggingFace (small download)...")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            config.MODEL_ID, subfolder="scheduler"
        )

        self.pipe = ZImagePipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
        ).to(config.DEVICE)

    def generate(self, input: Input) -> Output:
        import torch

        if isinstance(input.image_size, CustomImageSize):
            width, height = input.image_size.width, input.image_size.height
        else:
            width, height = IMAGE_SIZE_PRESETS[input.image_size]

        steps = input.num_inference_steps or 9
        seed = input.seed if input.seed is not None else int(torch.seed())
        generator = torch.Generator(config.DEVICE).manual_seed(seed)

        logger.info(
            "Generating t2i: prompt=%r size=%dx%d steps=%d guidance=%.1f seed=%d",
            input.prompt[:80],
            width,
            height,
            steps,
            input.guidance_scale,
            seed,
        )
        t0 = time.time()

        images = self.pipe(
            prompt=input.prompt,
            negative_prompt=input.negative_prompt or None,
            num_inference_steps=steps,
            guidance_scale=input.guidance_scale,
            height=height,
            width=width,
            num_images_per_prompt=input.num_images,
            generator=generator,
        ).images

        gen_time = time.time() - t0
        logger.info("Generation t2i complete in %.1fs", gen_time)

        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        return build_output(images, seed, gen_time, input, steps, model="z_image_turbo")

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)


class Flux2KleinApp:
    """FLUX.2 Klein 4B image-to-image (reference edit). Distilled: guidance 1.0, size from reference."""

    machine_type = "Apple-Silicon-MPS"

    def __init__(self):
        self.pipe = None
        self.warm = False

    def setup(self):
        import torch  # noqa: F401
        from huggingface_hub import snapshot_download

        logger.info("Ensuring FLUX.2 Klein 9B model files (gated repo, ~40 GB)...")
        t0 = time.time()
        token = os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")
        if not token:
            logger.warning("HF_TOKEN not set — Klein 9B download will fail if gated. Set HF_TOKEN in .env and restart.")
        # snapshot_download caches to HF_HOME / hf-cache; resumable
        snapshot_download(config.KLEIN_MODEL_ID, token=token, max_workers=4)
        logger.info("Model files ready in %.0fs", time.time() - t0)

        logger.info("Loading Flux2KleinPipeline %s ...", config.KLEIN_MODEL_ID)
        t0 = time.time()
        from diffusers import Flux2KleinPipeline

        self.pipe = Flux2KleinPipeline.from_pretrained(
            config.KLEIN_MODEL_ID,
            torch_dtype=config.DTYPE,
            local_files_only=True,
        ).to("cpu")
        logger.info("Flux2KleinPipeline loaded (cpu, will swap to %s on demand) in %.1fs", config.DEVICE, time.time() - t0)
        # warmup is done by ZStudio with proper swap (to avoid dual-resident OOM)
        self.warm = False

    def generate(self, input: Input) -> Output:
        import torch

        if not input.image:
            raise ValueError("Klein requires a reference image")

        image = _decode_data_uri(input.image)
        width = _snap_size(image.width)
        height = _snap_size(image.height)
        steps = min(input.num_inference_steps or config.KLEIN_DEFAULT_STEPS, config.KLEIN_MAX_STEPS)
        seed = input.seed if input.seed is not None else int(torch.seed())
        generator = torch.Generator(config.DEVICE).manual_seed(seed)

        logger.info(
            "Klein i2i: prompt=%r size=%dx%d steps=%d seed=%d",
            input.prompt[:80],
            width,
            height,
            steps,
            seed,
        )
        t0 = time.time()

        images = self.pipe(
            image=image,
            prompt=input.prompt,
            num_inference_steps=steps,
            guidance_scale=1.0,
            height=height,
            width=width,
            num_images_per_prompt=input.num_images,
            generator=generator,
        ).images

        gen_time = time.time() - t0
        logger.info("Klein generation complete in %.1fs", gen_time)

        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        return build_output(images, seed, gen_time, input, steps, model="flux2_klein_9b")

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)


class ZStudio:
    """Facade like ComfyUI: one pipeline resident at a time, swap on demand."""

    def __init__(self):
        self.zimage = ZImageApp()
        self.klein = Flux2KleinApp()
        self.loaded: Optional[str] = None  # "zimage" | "klein"

    def setup(self):
        import torch

        # Z-Image always
        self.zimage.setup()
        self.loaded = "zimage"
        # Klein optional (gated) — eager warm with correct swap for speed
        try:
            self.klein.setup()
            # keep only one resident: offload Z-Image, warm Klein, then swap back
            logger.info("Warming Klein 9B with swap (eager, for speed)...")
            t0 = time.time()
            # offload Z-Image
            try:
                self.zimage.pipe.to("cpu")
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            except Exception as e:
                logger.warning("Offload Z-Image before Klein warmup failed: %s", e)
            # warm Klein on mps
            try:
                self.klein.pipe.to(config.DEVICE)
                from PIL import Image as PILImage

                probe = PILImage.new("RGB", (512, 512), (128, 64, 32))
                self.klein.pipe(
                    image=probe,
                    prompt="a neutral test image",
                    num_inference_steps=2,
                    guidance_scale=1.0,
                    height=512,
                    width=512,
                    num_images_per_prompt=1,
                )
                self.klein.warm = True
                logger.info("Klein warmup complete in %.1fs", time.time() - t0)
            finally:
                self.klein.pipe.to("cpu")
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            # reload Z-Image as initial resident
            self.zimage.pipe.to(config.DEVICE)
            self.loaded = "zimage"
            logger.info("Eager swap warmup done (Z-Image resident)")
        except Exception as e:
            self.klein.pipe = None
            logger.warning("FLUX.2 Klein 9B not available (z-image still ready): %s", e, exc_info=True)
            # ensure Z-Image is back on device after failed Klein warmup
            try:
                if self.zimage.pipe is not None:
                    self.zimage.pipe.to(config.DEVICE)
                    self.loaded = "zimage"
            except Exception:
                pass

    @property
    def klein_available(self) -> bool:
        return self.klein.pipe is not None

    def _ensure(self, target: str):
        import torch

        if self.loaded == target:
            # ensure target is on device (in case it was offloaded)
            app = self.zimage if target == "zimage" else self.klein
            # quick check: if pipe device is cpu, move it
            try:
                # Flux pipeline has .device property via execution device
                if target == "zimage" and getattr(app.pipe, "device", None) is not None:
                    if str(app.pipe.device) == "cpu":
                        logger.info("Swapping %s to %s ...", target, config.DEVICE)
                        app.pipe.to(config.DEVICE)
                        self.loaded = target
                        return
                if target == "klein" and getattr(app.pipe, "device", None) is not None:
                    if str(app.pipe.device) == "cpu":
                        pass  # fall through to swap
            except Exception:
                pass
            return

        logger.info("Swapping pipelines: %s -> %s", self.loaded, target)
        t0 = time.time()
        # offload current
        try:
            if self.loaded == "zimage" and self.zimage.pipe is not None:
                self.zimage.pipe.to("cpu")
            elif self.loaded == "klein" and self.klein.pipe is not None:
                self.klein.pipe.to("cpu")
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception as e:
            logger.warning("Offload failed: %s", e)

        # load target
        try:
            if target == "zimage":
                self.zimage.pipe.to(config.DEVICE)
            else:
                self.klein.pipe.to(config.DEVICE)
        except Exception as e:
            logger.error("Failed to load %s to %s: %s", target, config.DEVICE, e)
            raise
        logger.info("Swap complete in %.1fs", time.time() - t0)
        self.loaded = target

    def generate(self, input: Input) -> Output:
        if input.image:
            if not self.klein_available:
                raise RuntimeError(
                    "FLUX.2 Klein 9B not loaded — ensure HF_TOKEN is set, you accepted the license at https://huggingface.co/black-forest-labs/FLUX.2-klein-9B, and restart the server"
                )
            self._ensure("klein")
            return self.klein.generate(input)
        self._ensure("zimage")
        return self.zimage.generate(input)

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)
