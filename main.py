#!/usr/bin/env python3
"""Video-to-Text Pipeline -- all settings live in config.py."""

import asyncio
import logging
import sys

from config import PipelineConfig
from pipeline import run_pipeline


def setup_logging(config: PipelineConfig):
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)

    fh = logging.FileHandler(config.log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)


def main():
    config = PipelineConfig()
    setup_logging(config)

    logger = logging.getLogger(__name__)
    logger.info("Pipeline started")
    logger.info("Config: %s", config)

    if not config.input_folder.is_dir():
        logger.error("Input folder does not exist: %s", config.input_folder)
        sys.exit(1)

    results = asyncio.run(run_pipeline(config))

    if not results:
        print("\nNo videos to process (all already transcribed, or folder is empty).")
        sys.exit(0)

    print("\n--- Results ---")
    for name, status in results.items():
        mark = "OK" if status == "ok" else "FAILED"
        print(f"  [{mark}] {name}")

    failed = sum(1 for v in results.values() if v != "ok")
    if failed:
        print(f"\n{failed} file(s) failed. Check logs above and {config.log_file} for details.")
        sys.exit(1)
    else:
        print(f"\nAll {len(results)} file(s) transcribed successfully.")
        print(f"Detailed log: {config.log_file}")


if __name__ == "__main__":
    main()
