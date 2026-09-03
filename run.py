"""Z-Image Studio entry point for macOS / Apple Silicon.

Usage:
    python run.py                # start the FastAPI server
    python run.py --load-only    # load the model and exit (sanity check)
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

    parser = argparse.ArgumentParser(description="Z-Image Studio inference server")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Load the model on %s and exit" % config.DEVICE,
    )
    args = parser.parse_args()

    if args.load_only:
        from app import ZImageApp

        app = ZImageApp()
        app.setup()
        print(f"Model loaded successfully on device: {config.DEVICE}")
        return

    uvicorn.run("server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()