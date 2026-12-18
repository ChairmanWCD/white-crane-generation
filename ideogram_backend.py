"""Ideogram 4.6 image-editing backend via a local DiffusionBear service.

The backend process is started on demand (and stopped when idle) from the
DiffusionBear checkout in IDEOGRAM_BACKEND_DIR. Reference images are copied
into its uploads dir (the API only accepts paths under gallery/uploads),
submitted as a job, polled, and the resulting bytes are downloaded.
"""

import base64
import binascii
import io
import json
import logging
import os
import subprocess
import time
import urllib.parse
import urllib.request
import uuid

from PIL import Image, ImageOps

import config
from _proc import terminate_process_group
from app import Input, Output, build_output, resolve_image_size

logger = logging.getLogger("ideogram.backend")

IDEOGRAM_MODEL_NAME = "ideogram_4_6_q4"


def _load_reference_bytes(reference: str) -> bytes:
    if reference.startswith("data:"):
        header, separator, data = reference.partition(",")
        if not separator or ";base64" not in header.lower():
            raise ValueError("data URI references must be base64-encoded")
        mime = header[5:].split(";", 1)[0].strip().lower()
        if mime and not mime.startswith("image/"):
            raise ValueError(f"unsupported reference data URI type: {mime}")
        try:
            raw = base64.b64decode("".join(data.split()), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"invalid base64 reference image: {exc}") from exc
    elif reference.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(reference)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("reference URL must be an http(s) URL")
        request = urllib.request.Request(
            reference, headers={"User-Agent": "White-Crane-Generation/4.0"}
        )
        with urllib.request.urlopen(
            request, timeout=config.IDEOGRAM_DOWNLOAD_TIMEOUT
        ) as response:
            raw = response.read(config.IDEOGRAM_MAX_BYTES + 1)
    else:
        raise ValueError("each reference must be a data URI or an http(s) URL")
    if len(raw) > config.IDEOGRAM_MAX_BYTES:
        raise ValueError(f"reference image exceeds {config.IDEOGRAM_MAX_BYTES} bytes")
    if not raw:
        raise ValueError("reference image is empty")
    return raw


def _materialize_references(references):
    """Decode/validate references into DiffusionBear's uploads dir. Returns paths."""
    os.makedirs(config.IDEOGRAM_UPLOADS_DIR, exist_ok=True)
    token = uuid.uuid4().hex
    paths = []
    try:
        for index, reference in enumerate(references, 1):
            raw = _load_reference_bytes(reference)
            try:
                with Image.open(io.BytesIO(raw)) as opened:
                    opened.load()
                    if opened.width * opened.height > config.IDEOGRAM_MAX_PIXELS:
                        raise ValueError(
                            f"reference {index} exceeds "
                            f"{config.IDEOGRAM_MAX_PIXELS} pixels"
                        )
                    image = ImageOps.exif_transpose(opened)
                    if image.mode in ("RGBA", "LA") or (
                        image.mode == "P" and "transparency" in image.info
                    ):
                        rgba = image.convert("RGBA")
                        background = Image.new("RGBA", rgba.size, "white")
                        image = Image.alpha_composite(background, rgba).convert("RGB")
                    else:
                        image = image.convert("RGB")
                    path = os.path.join(
                        config.IDEOGRAM_UPLOADS_DIR, f"wc-{token}-{index}.png"
                    )
                    image.save(path, format="PNG")
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(
                    f"reference {index} is not a valid image: {exc}"
                ) from exc
            paths.append(path)
    except Exception:
        for path in paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        raise
    return paths


class IdeogramStudio:
    def __init__(self):
        self._proc = None
        self._log_fh = None
        self._last_used = 0.0

    # -- backend lifecycle ---------------------------------------------------
    def _healthy(self):
        try:
            with urllib.request.urlopen(
                config.IDEOGRAM_BASE_URL + "/api/version", timeout=2
            ) as response:
                return response.status == 200
        except Exception:
            return False

    def _stop_owned_backend(self):
        if self._proc is not None:
            terminate_process_group(self._proc)
            logger.info("Ideogram backend stopped")
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
        self._proc = None
        self._log_fh = None

    def _ensure_backend(self):
        if self._healthy():
            return
        if self._proc is not None and self._proc.poll() is None:
            # Owned process still starting; fall through to the wait loop.
            pass
        else:
            self._proc = None
            logs_dir = os.path.join(config._REPO_DIR, "logs")
            os.makedirs(logs_dir, exist_ok=True)
            self._log_fh = open(
                os.path.join(logs_dir, "ideogram-backend.log"), "a", buffering=1
            )
            logger.info("Starting DiffusionBear backend on %s", config.IDEOGRAM_BASE_URL)
            self._proc = subprocess.Popen(
                [
                    config.IDEOGRAM_PYTHON,
                    "-m",
                    "uvicorn",
                    "main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    urllib.parse.urlparse(config.IDEOGRAM_BASE_URL).port.__str__(),
                ],
                cwd=config.IDEOGRAM_BACKEND_DIR,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        deadline = time.time() + config.IDEOGRAM_STARTUP_TIMEOUT
        while time.time() < deadline:
            if self._healthy():
                self._last_used = time.time()
                logger.info("Ideogram backend ready (pid=%s)", self._proc.pid)
                return
            if self._proc.poll() is not None:
                break
            time.sleep(1)
        self._stop_owned_backend()
        raise RuntimeError(
            "DiffusionBear backend failed to start; "
            "see logs/ideogram-backend.log"
        )

    # -- HTTP helpers ---------------------------------------------------------
    def _http_json(self, method, path, payload=None, timeout=30):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            config.IDEOGRAM_BASE_URL + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _http_bytes(self, path, timeout=180):
        with urllib.request.urlopen(
            config.IDEOGRAM_BASE_URL + path, timeout=timeout
        ) as response:
            return response.read()

    # -- service --------------------------------------------------------------
    def setup(self):
        if not os.path.isfile(config.IDEOGRAM_PYTHON):
            raise FileNotFoundError(
                f"Ideogram python not found at {config.IDEOGRAM_PYTHON}"
            )
        if not os.path.isdir(config.IDEOGRAM_BACKEND_DIR):
            raise FileNotFoundError(
                f"DiffusionBear backend dir not found: {config.IDEOGRAM_BACKEND_DIR}"
            )
        model_dir = os.path.join(
            config.IDEOGRAM_BACKEND_DIR,
            "data",
            "models",
            config.IDEOGRAM_MODEL_ID,
        )
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"Ideogram model dir not found: {model_dir}")
        os.makedirs(config.IDEOGRAM_UPLOADS_DIR, exist_ok=True)
        logger.info("Ideogram backend ready (lazy DiffusionBear process)")

    def generate(self, input: Input) -> Output:
        if not input.references:
            raise ValueError("Ideogram editing requires at least one reference image")
        if len(input.references) > config.IDEOGRAM_MAX_REFERENCES:
            raise ValueError(
                f"Ideogram accepts at most {config.IDEOGRAM_MAX_REFERENCES} references"
            )
        width, height = resolve_image_size(input.image_size)
        seed = (
            input.seed
            if input.seed is not None and input.seed >= 0
            else int(time.time()) % (2**31)
        )
        prompt = input.prompt.strip()
        if "<picture" not in prompt.lower():
            prompt = f"Edit <Picture 1>. {prompt}" if prompt else "Edit <Picture 1>."

        if (
            self._proc is not None
            and self._proc.poll() is None
            and time.time() - self._last_used > config.IDEOGRAM_IDLE_SECONDS
        ):
            logger.info("Ideogram backend idle timeout; restarting")
            self._stop_owned_backend()

        reference_paths = _materialize_references(input.references)
        t0 = time.time()
        try:
            self._ensure_backend()
            payload = {
                "model": config.IDEOGRAM_MODEL_ID,
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": config.IDEOGRAM_STEPS,
                "seed": seed,
                "reference_images": reference_paths,
                "magic_prompt": False,
            }
            logger.info(
                "Ideogram editing: prompt=%r size=%dx%d steps=%d refs=%d seed=%d",
                prompt[:80], width, height, config.IDEOGRAM_STEPS,
                len(reference_paths), seed,
            )
            submitted = self._http_json("POST", "/api/generate", payload, timeout=60)
            job_id = submitted["job_id"]
            deadline = time.time() + config.IMAGE_TIMEOUT_SECONDS
            final = None
            while time.time() < deadline:
                status = self._http_json("GET", f"/api/jobs/{job_id}", timeout=30)
                state = status.get("status")
                if state in ("done", "error", "cancelled"):
                    final = status
                    break
                time.sleep(5)
            if final is None:
                try:
                    self._http_json("POST", f"/api/jobs/{job_id}/cancel", {}, timeout=10)
                except Exception:
                    pass
                self._stop_owned_backend()
                raise RuntimeError(
                    f"Ideogram edit timed out after {config.IMAGE_TIMEOUT_SECONDS}s"
                )
            if final.get("status") != "done":
                raise RuntimeError(
                    f"Ideogram edit {final.get('status')}: {final.get('error', '')}"
                )
            result_id = final["results"][0]["id"]
            raw = self._http_bytes(f"/api/images/{result_id}/file")
            with Image.open(io.BytesIO(raw)) as generated:
                generated.load()
                images = [generated.convert("RGB")]
        finally:
            for path in reference_paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
        self._last_used = time.time()

        gen_time = time.time() - t0
        logger.info("Ideogram edit complete in %.1fs", gen_time)
        result = build_output(
            images, seed, gen_time, input, config.IDEOGRAM_STEPS,
            model=IDEOGRAM_MODEL_NAME,
        )
        result.timings["prompt_expanded"] = False
        result.timings["reference_count"] = len(input.references)
        result.timings["ideogram_steps"] = config.IDEOGRAM_STEPS
        return result

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)

    def close(self):
        self._stop_owned_backend()
