"""Long-lived Z-Image worker (run in .venv). JSON lines on stdin/stdout.

Protocol: each request line is {"id": ..., "prompt": ..., "output": ...,
"width": int, "height": int, "steps": int, "seed": int}. Each response line
is {"id": ..., "ok": true} or {"id": ..., "ok": false, "error": "..."}.
Exits when stdin closes or when the parent process dies.
"""

import json
import os
import sys
import threading
import time

import torch

from app import ZImageApp

_parent_pid = os.getppid()


def _watch_parent():
    while True:
        if os.getppid() != _parent_pid:
            os._exit(0)
        time.sleep(5)


def main():
    threading.Thread(target=_watch_parent, daemon=True).start()
    app = ZImageApp()
    app.setup()
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        request_id = request.get("id")
        try:
            generator = torch.Generator("mps").manual_seed(int(request["seed"]))
            images = app.pipe(
                prompt=request["prompt"],
                negative_prompt=None,
                num_inference_steps=int(request["steps"]),
                guidance_scale=0.0,
                height=int(request["height"]),
                width=int(request["width"]),
                num_images_per_prompt=1,
                generator=generator,
            ).images
            images[0].save(request["output"])
            print(json.dumps({"id": request_id, "ok": True}), flush=True)
        except Exception as exc:  # keep worker alive for the next job
            print(
                json.dumps({"id": request_id, "ok": False, "error": str(exc)}),
                flush=True,
            )


if __name__ == "__main__":
    main()
