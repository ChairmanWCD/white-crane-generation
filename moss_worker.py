"""MOSS text-to-image worker (run in .venv-moss, one job per process)."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from moss_image_mlx import MOSSImagePipeline, Request, save
from moss_image_mlx.cli import resolve_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))

    t0 = time.time()
    pipe = MOSSImagePipeline(
        resolve_model(request.get("model_tier", "8bit")),
        loras=[(request["lora_path"], 1.0, mx.float32)],
    )
    req = Request(
        prompt=request["prompt"],
        negative_prompt="",
        width=int(request["width"]),
        height=int(request["height"]),
        seed=int(request["seed"]),
        guidance=1.0,
        sigmas=[1.0, 0.91, 0.717, 0.024, 0.0],
        uncond_skip_layers=[],
    )

    def progress(i, n):
        print(f"step {i + 1}/{n} elapsed={time.time() - t0:.1f}s", flush=True)

    image = pipe(req, on_step=progress)
    save(image, req, request["output_path"], {"timings": dict(pipe.timings)})
    print("TOTAL_SECONDS=", round(time.time() - t0, 1), flush=True)
    print("PIPE_TIMINGS=", pipe.timings, flush=True)


if __name__ == "__main__":
    main()
