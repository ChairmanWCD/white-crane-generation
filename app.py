import os
import time
import uuid
import base64
import logging
from enum import Enum
from typing import Optional, List, Union

from pydantic import BaseModel, Field, field_validator

import config

logger = logging.getLogger("zimage.app")


class ImageSizePreset(str, Enum):
    square_hd = "square_hd"
    square = "square"
    portrait_4_3 = "portrait_4_3"
    portrait_16_9 = "portrait_16_9"
    landscape_4_3 = "landscape_4_3"
    landscape_16_9 = "landscape_16_9"
    landscape_1080p = "landscape_1080p"
    portrait_1080p = "portrait_1080p"


IMAGE_SIZE_PRESETS = {
    ImageSizePreset.square_hd: (1024, 1024),
    ImageSizePreset.square: (1024, 1024),
    ImageSizePreset.portrait_4_3: (896, 1152),
    ImageSizePreset.portrait_16_9: (768, 1344),
    ImageSizePreset.landscape_4_3: (1152, 896),
    ImageSizePreset.landscape_16_9: (1344, 768),
    # Sizes use multiples of 32; 1088 is the nearest valid height to 1080.
    ImageSizePreset.landscape_1080p: (1920, 1088),
    ImageSizePreset.portrait_1080p: (1088, 1920),
}


def resolve_image_size(image_size) -> tuple:
    """Return (width, height) for a preset or CustomImageSize."""
    if isinstance(image_size, CustomImageSize):
        return image_size.width, image_size.height
    return IMAGE_SIZE_PRESETS[image_size]


class CustomImageSize(BaseModel):
    width: int = Field(ge=256, le=config.IMAGE_MAX_DIM)
    height: int = Field(ge=256, le=config.IMAGE_MAX_DIM)

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_32(cls, v: int) -> int:
        if v % 32 != 0:
            raise ValueError("width and height must be multiples of 32")
        return v

    @field_validator("height")
    @classmethod
    def _area_cap(cls, v: int, info) -> int:
        width = info.data.get("width")
        if width is not None and width * v > config.IMAGE_MAX_PIXELS:
            raise ValueError(
                f"image area exceeds {config.IMAGE_MAX_PIXELS} pixels (1080p max)"
            )
        return v


class Input(BaseModel):
    prompt: str = Field(description="Text prompt for image generation")
    model: str = Field(
        default="moss",
        pattern="^(moss|zimage|ideogram)$",
        description=(
            "Backend: moss (default T2I), zimage (T2I fallback), "
            "or ideogram (reference-image editing, requires references)"
        ),
    )
    image_size: Union[ImageSizePreset, CustomImageSize] = Field(
        default=ImageSizePreset.square_hd,
        description="Image size preset or custom {width, height}",
    )
    num_inference_steps: Optional[int] = Field(default=None, ge=1, le=10)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=20.0)
    negative_prompt: str = Field(
        default="", description="Negative prompt (ignored when guidance_scale=0)"
    )
    seed: Optional[int] = None
    references: List[str] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "Ordered reference images for Ideogram i2i editing: data URIs or "
            "http(s) URLs (max 3). Refer to them as <Picture 1>, <Picture 2>, ..."
        ),
    )
    num_images: int = Field(default=1, ge=1, le=4)
    output_format: str = Field(default="png", pattern="^(png|jpeg)$")
    sync_mode: bool = Field(
        default=False, description="Return base64 data URIs instead of file URLs"
    )
    enable_safety_checker: bool = Field(
        default=True,
        description="Z-Image has no built-in safety checker; kept for API compatibility",
    )

    @field_validator("references")
    @classmethod
    def _validate_references(cls, values: List[str]) -> List[str]:
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("references must be non-empty strings")
            if not value.startswith(("data:", "http://", "https://")):
                raise ValueError(
                    "each reference must be a data URI or an http(s) URL"
                )
        return values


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
    model: str = Field(
        default="moss_sft_4step", description="Model that generated the image"
    )


def build_output(images, seed, gen_time, input, steps, model="moss_sft_4step"):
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


class ZStudio:
    """Z-Image Turbo text-to-image only (single resident pipeline)."""

    def __init__(self):
        self.zimage = ZImageApp()

    def setup(self):
        self.zimage.setup()

    def generate(self, input: Input) -> Output:
        return self.zimage.generate(input)

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)
