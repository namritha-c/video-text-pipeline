#!/usr/bin/env python3
"""End-to-end test: real ffmpeg-python extraction + mocked transcription."""

import asyncio
import logging
import time
from unittest.mock import patch

from config import PipelineConfig
from pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


async def fake_transcribe_chunk(chunk_bytes, chunk_name, client, config, semaphore):
    """Return mock text instead of hitting vllm."""
    async with semaphore:
        await asyncio.sleep(0.01)
        size_kb = len(chunk_bytes) / 1024
        return f"[MOCK chunk {chunk_name}, {size_kb:.0f}KB]"


async def main():
    config = PipelineConfig(overwrite=True)

    start = time.perf_counter()

    with patch("pipeline.transcribe_chunk", side_effect=fake_transcribe_chunk):
        results = await run_pipeline(config)

    elapsed = time.perf_counter() - start

    print(f"\n{'='*50}")
    print(f"Finished in {elapsed:.2f}s")
    for name, status in results.items():
        print(f"  [{status.upper()}] {name}")

    # Show audio cache
    cache = config.audio_cache_folder
    if cache.exists():
        wavs = list(cache.glob("*.wav"))
        print(f"\nAudio cache ({cache}): {len(wavs)} file(s)")
        for w in sorted(wavs):
            print(f"  {w.name}  ({w.stat().st_size / 1024 / 1024:.1f} MB)")

    # Show output files
    print(f"\nOutput files:")
    for f in sorted(config.output_folder.iterdir()):
        content = f.read_text()
        print(f"  {f.name}  ({f.stat().st_size} bytes)")
        print(f"    First 150 chars: {content[:150]}...")

    # Run again to test audio cache hit
    print(f"\n{'='*50}")
    print("Running again (audio cache should be hit)...")
    config2 = PipelineConfig(overwrite=True)
    start2 = time.perf_counter()
    with patch("pipeline.transcribe_chunk", side_effect=fake_transcribe_chunk):
        results2 = await run_pipeline(config2)
    elapsed2 = time.perf_counter() - start2
    print(f"Second run finished in {elapsed2:.2f}s (extraction should be near-instant)")


if __name__ == "__main__":
    asyncio.run(main())
