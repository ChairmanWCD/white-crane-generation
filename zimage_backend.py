"""Z-Image Turbo backend: on-demand persistent worker subprocess (.venv).

The worker loads the ~19 GB pipeline once, serves sequential jobs over
JSON lines, and is terminated after an idle period so it does not sit
resident alongside other models indefinitely.
"""

import json
import logging
import os
import queue
import random
import subprocess
import threading
import time
import uuid

from PIL import Image

import config
from _proc import terminate_process_group
from app import Input, Output, build_output, resolve_image_size

logger = logging.getLogger("zimage.backend")

Z_MODEL_NAME = "z_image_turbo"


class ZStudio:
    def __init__(self):
        self._proc = None
        self._responses = None
        self._reader = None
        self._lock = threading.Lock()
        self._last_used = 0.0

    def setup(self):
        if not os.path.isfile(config.ZIMAGE_PYTHON):
            raise FileNotFoundError(f"Z-Image python not found: {config.ZIMAGE_PYTHON}")
        if not os.path.isfile(config.ZIMAGE_WORKER_SCRIPT):
            raise FileNotFoundError(
                f"Z-Image worker not found: {config.ZIMAGE_WORKER_SCRIPT}"
            )
        logger.info("Z-Image backend ready (lazy on-demand worker)")

    def _start_worker(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = config._REPO_DIR + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        proc = subprocess.Popen(
            [config.ZIMAGE_PYTHON, config.ZIMAGE_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            cwd=config._REPO_DIR,
            env=env,
            start_new_session=True,
        )
        responses = queue.Queue()

        def _reader():
            for line in proc.stdout:
                responses.put(line.strip())

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        try:
            ready = json.loads(responses.get(timeout=config.ZIMAGE_STARTUP_TIMEOUT))
        except Exception as exc:
            terminate_process_group(proc)
            raise RuntimeError(f"Z-Image worker failed to start: {exc}") from exc
        if not ready.get("ready"):
            terminate_process_group(proc)
            raise RuntimeError(f"Z-Image worker not ready: {ready}")
        self._proc = proc
        self._responses = responses
        self._reader = reader
        self._last_used = time.time()
        logger.info("Z-Image worker started (pid=%s)", proc.pid)

    def _stop_worker(self):
        if self._proc is not None:
            terminate_process_group(self._proc)
            logger.info("Z-Image worker stopped")
        self._proc = None
        self._responses = None
        self._reader = None

    def _ensure_worker(self):
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
            self._responses = None
        if self._proc is None:
            self._start_worker()
        elif time.time() - self._last_used > config.ZIMAGE_IDLE_SECONDS:
            logger.info("Z-Image worker idle timeout; restarting")
            self._stop_worker()
            self._start_worker()

    def generate(self, input: Input) -> Output:
        width, height = resolve_image_size(input.image_size)
        steps = input.num_inference_steps or 9
        seed = (
            input.seed
            if input.seed is not None and input.seed >= 0
            else random.SystemRandom().randrange(2**31)
        )
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(config.OUTPUT_DIR, f".z-{uuid.uuid4().hex}.png")
        request_id = uuid.uuid4().hex
        t0 = time.time()
        with self._lock:
            self._ensure_worker()
            request = {
                "id": request_id,
                "prompt": input.prompt,
                "output": output_path,
                "width": width,
                "height": height,
                "steps": steps,
                "seed": seed,
            }
            try:
                self._proc.stdin.write(json.dumps(request) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self._stop_worker()
                raise RuntimeError(f"Z-Image worker unavailable: {exc}") from exc
            logger.info(
                "Z-Image generating: prompt=%r size=%dx%d steps=%d seed=%d",
                input.prompt[:80], width, height, steps, seed,
            )
            try:
                line = self._responses.get(timeout=config.IMAGE_TIMEOUT_SECONDS)
            except queue.Empty as exc:
                self._stop_worker()
                raise RuntimeError(
                    f"Z-Image generation timed out after {config.IMAGE_TIMEOUT_SECONDS}s"
                ) from exc
            self._last_used = time.time()
            response = json.loads(line)
            if not response.get("ok") or not os.path.isfile(output_path):
                raise RuntimeError(
                    f"Z-Image worker failed: {response.get('error', 'unknown error')}"
                )
            try:
                with Image.open(output_path) as generated:
                    generated.load()
                    images = [generated.convert("RGB")]
            finally:
                try:
                    os.remove(output_path)
                except FileNotFoundError:
                    pass
        gen_time = time.time() - t0
        logger.info("Z-Image generation complete in %.1fs", gen_time)
        result = build_output(images, seed, gen_time, input, steps, model=Z_MODEL_NAME)
        result.timings["prompt_expanded"] = False
        result.timings["reference_count"] = 0
        return result

    def generate_sync(self, input: Input) -> Output:
        return self.generate(input)

    def close(self):
        with self._lock:
            self._stop_worker()
