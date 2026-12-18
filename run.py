"""White Crane generation server entry point (MOSS + Z-Image).

Usage:
    python run.py                # start the FastAPI server
    python run.py --load-only    # verify runtimes and weights, then exit
"""

import argparse
import logging

import uvicorn

import config


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="White Crane inference server (MOSS-Image-SFT + Z-Image Turbo)"
    )
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Verify the MOSS/Z-Image runtimes and weights, then exit",
    )
    args = parser.parse_args()

    if args.load_only:
        from server import BackendRouter

        backend = BackendRouter()
        backend.setup()
        print(f"Backends ready (MOSS LoRA: {config.MOSS_LORA_PATH})")
        return

    uvicorn.run("server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
