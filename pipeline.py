import asyncio
import logging
import resource
import time
from pathlib import Path

import httpx
from tqdm.asyncio import tqdm as atqdm

from config import PipelineConfig
from extractor import extract_audio
from transcriber import iter_wav_chunks, transcribe_chunk

logger = logging.getLogger(__name__)


def _mem_mb() -> float:
    """Current process RSS in MB (works on Linux and macOS)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def discover_videos(config: PipelineConfig) -> list[Path]:
    all_videos = sorted(
        p
        for p in config.input_folder.iterdir()
        if p.suffix.lower() in config.video_extensions
    )
    logger.info("Found %d video(s) in %s", len(all_videos), config.input_folder)

    if config.overwrite:
        return all_videos

    done_stems: set[str] = set()
    if config.output_folder.is_dir():
        done_stems = {p.stem for p in config.output_folder.iterdir() if p.suffix == ".md"}

    video_stems = {v.stem for v in all_videos}
    pending_stems = video_stems - done_stems
    skipped = len(all_videos) - len(pending_stems)

    videos = [v for v in all_videos if v.stem in pending_stems]
    if skipped:
        logger.info("Checkpoint: skipping %d already-transcribed video(s)", skipped)
    return videos


def save_transcription(text: str, video_name: str, config: PipelineConfig) -> Path:
    stem = Path(video_name).stem
    out_path = config.output_folder / f"{stem}.md"
    out_path.write_text(
        f"# Transcription: {video_name}\n\n{text}\n",
        encoding="utf-8",
    )
    return out_path


async def _extract_all(
    videos: list[Path],
    config: PipelineConfig,
    pbar: atqdm,
) -> dict[str, Path]:
    """Extract audio from videos, skipping any that already have a cached WAV."""
    sem = asyncio.Semaphore(config.max_extract_workers)
    results: dict[str, Path] = {}
    cache_hits = 0

    async def _do(video: Path):
        nonlocal cache_hits
        audio_path = config.audio_cache_folder / f"{video.stem}.wav"

        if audio_path.exists() and audio_path.stat().st_size > 0:
            logger.info("Audio cache hit: %s", audio_path.name)
            results[video.name] = audio_path
            cache_hits += 1
            pbar.update(1)
            return

        async with sem:
            try:
                await extract_audio(video, audio_path, config)
                results[video.name] = audio_path
            except Exception:
                logger.exception("Failed to extract audio from %s", video.name)
            finally:
                pbar.update(1)

    await asyncio.gather(*[_do(v) for v in videos])
    logger.info("Extraction done: %d cached, %d extracted, %d failed",
                cache_hits, len(results) - cache_hits, len(videos) - len(results))
    return results


async def _transcribe_video(
    video_name: str,
    audio_path: Path,
    client: httpx.AsyncClient,
    config: PipelineConfig,
    global_sem: asyncio.Semaphore,
) -> str | None:
    """Chunk one audio file and fire all its chunks concurrently.

    Uses iter_wav_chunks (generator) so only one chunk WAV lives in memory
    at a time during the chunking phase. Once all tasks are created, the
    chunk bytes are held by the tasks until the HTTP request completes.
    """
    t0 = time.perf_counter()

    try:
        tasks: list[asyncio.Task] = []
        total_chunks = 0
        for idx, n_total, wav_bytes in iter_wav_chunks(audio_path, config):
            total_chunks = n_total
            chunk_name = f"{audio_path.stem}_chunk{idx:04d}.wav"
            task = asyncio.create_task(
                transcribe_chunk(wav_bytes, chunk_name, client, config, global_sem)
            )
            tasks.append(task)
    except Exception:
        logger.exception("Failed to split audio for %s", video_name)
        return None

    chunk_time = time.perf_counter() - t0
    logger.info(
        "Chunked %s: %d chunks in %.2fs (mem: %.0f MB) -- firing all concurrently",
        video_name, total_chunks, chunk_time, _mem_mb(),
    )

    results: list[str | BaseException] = await asyncio.gather(
        *tasks, return_exceptions=True,
    )
    api_time = time.perf_counter() - t0 - chunk_time

    texts: list[str] = []
    failed = False
    for i, res in enumerate(results):
        if isinstance(res, BaseException):
            logger.error("Chunk %d of %s failed: %s", i, video_name, res)
            failed = True
        else:
            texts.append(res.strip())

    total_time = time.perf_counter() - t0
    logger.info(
        "Transcription %s for %s: chunk=%.2fs  api=%.2fs  total=%.2fs",
        "FAILED" if failed else "OK", video_name, chunk_time, api_time, total_time,
    )

    if failed:
        return None

    return " ".join(texts)


async def run_pipeline(config: PipelineConfig) -> dict[str, str]:
    """Run the full extraction -> transcription pipeline. Returns {filename: status}."""
    pipeline_start = time.perf_counter()
    logger.info("Memory at start: %.0f MB", _mem_mb())

    config.output_folder.mkdir(parents=True, exist_ok=True)
    config.audio_cache_folder.mkdir(parents=True, exist_ok=True)

    # --- Discover ---
    t0 = time.perf_counter()
    videos = discover_videos(config)
    logger.info("Discovery took %.2fs", time.perf_counter() - t0)

    if not videos:
        logger.warning("No videos found in %s", config.input_folder)
        return {}

    total = len(videos)

    # --- Stage 1: Extract audio (with cache) ---
    t0 = time.perf_counter()
    pbar_extract = atqdm(total=total, desc="Extracting audio", unit="vid")
    audio_map = await _extract_all(videos, config, pbar_extract)
    pbar_extract.close()
    extract_time = time.perf_counter() - t0
    logger.info("Stage 1 (extraction) took %.2fs  |  mem: %.0f MB", extract_time, _mem_mb())

    if not audio_map:
        logger.error("All extractions failed")
        return {v.name: "failed" for v in videos}

    # --- Stage 2: Transcribe (one video at a time for memory, chunks concurrent) ---
    t0 = time.perf_counter()
    global_sem = asyncio.Semaphore(config.max_concurrent_requests)
    results: dict[str, str] = {}

    pbar_transcribe = atqdm(total=len(audio_map), desc="Transcribing    ", unit="vid")

    async with httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=config.max_concurrent_requests,
            max_keepalive_connections=config.max_concurrent_requests,
        ),
    ) as client:
        for video_name, audio_path in audio_map.items():
            text = await _transcribe_video(
                video_name, audio_path, client, config, global_sem,
            )
            if text is not None:
                save_transcription(text, video_name, config)
                results[video_name] = "ok"
                logger.info("Saved transcription for %s", video_name)
            else:
                results[video_name] = "failed"
            pbar_transcribe.update(1)

    pbar_transcribe.close()
    transcribe_time = time.perf_counter() - t0
    logger.info("Stage 2 (transcription) took %.2fs  |  mem: %.0f MB", transcribe_time, _mem_mb())

    # Mark videos that failed extraction
    for v in videos:
        if v.name not in results and v.name not in audio_map:
            results[v.name] = "failed"

    # --- Summary ---
    ok = sum(1 for v in results.values() if v == "ok")
    failed_count = sum(1 for v in results.values() if v == "failed")
    total_time = time.perf_counter() - pipeline_start

    logger.info("=" * 60)
    logger.info("PIPELINE TIMING SUMMARY")
    logger.info("  Discovery:    %.2fs", time.perf_counter() - pipeline_start - extract_time - transcribe_time)
    logger.info("  Extraction:   %.2fs", extract_time)
    logger.info("  Transcription:%.2fs", transcribe_time)
    logger.info("  Total:        %.2fs", total_time)
    logger.info("  Peak memory:  %.0f MB", _mem_mb())
    logger.info("  Result:       %d succeeded, %d failed out of %d", ok, failed_count, total)
    logger.info("=" * 60)

    return results
