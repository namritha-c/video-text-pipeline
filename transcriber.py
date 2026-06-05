import asyncio
import io
import logging
import math
import struct
import wave
from pathlib import Path
from typing import Generator

import httpx

from config import PipelineConfig

logger = logging.getLogger(__name__)


def _rms_of_window(samples: list[int]) -> float:
    if not samples:
        return float("inf")
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _find_silence_split(
    pcm: bytes,
    target_frame: int,
    framerate: int,
    sampwidth: int,
    n_channels: int,
    total_frames: int,
    search_window_sec: float,
    window_ms: int,
) -> int:
    """Find the quietest spot near target_frame within +/- search_window_sec."""
    bytes_per_sample = sampwidth
    bytes_per_frame = n_channels * bytes_per_sample
    search_frames = int(framerate * search_window_sec)
    window_frames = int(framerate * window_ms / 1000)

    lo = max(0, target_frame - search_frames)
    hi = min(total_frames - window_frames, target_frame + search_frames)

    if lo >= hi:
        return min(target_frame, total_frames)

    fmt_char = {1: "b", 2: "<h", 4: "<i"}.get(bytes_per_sample, "<h")

    best_frame = target_frame
    best_rms = float("inf")
    step = max(1, window_frames // 2)

    for f in range(lo, hi, step):
        start_byte = f * bytes_per_frame
        end_byte = start_byte + window_frames * bytes_per_frame
        chunk = pcm[start_byte:end_byte]

        samples = []
        for i in range(0, len(chunk), bytes_per_frame):
            raw = chunk[i : i + bytes_per_sample]
            if len(raw) == bytes_per_sample:
                samples.append(struct.unpack(fmt_char, raw)[0])

        rms = _rms_of_window(samples)
        if rms < best_rms:
            best_rms = rms
            best_frame = f + window_frames // 2

    return best_frame


def _pcm_to_wav(pcm: bytes, n_channels: int, sampwidth: int, framerate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(n_channels)
        out.setsampwidth(sampwidth)
        out.setframerate(framerate)
        out.writeframes(pcm)
    return buf.getvalue()


def iter_wav_chunks(
    audio_path: Path, config: PipelineConfig,
) -> Generator[tuple[int, int, bytes], None, None]:
    """Yield (chunk_index, total_chunks, wav_bytes) one at a time.

    Reads the full PCM once but only materialises one WAV chunk at a time,
    keeping peak memory close to (full_pcm + one_chunk) instead of
    (full_pcm + all_chunks).
    """
    with wave.open(str(audio_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        all_pcm = wf.readframes(n_frames)

    bytes_per_frame = n_channels * sampwidth
    target_chunk_frames = framerate * config.chunk_duration

    # First pass: compute split points
    splits: list[int] = [0]
    pos = 0
    while pos < n_frames:
        target_end = pos + target_chunk_frames
        if target_end >= n_frames:
            end = n_frames
        else:
            end = _find_silence_split(
                all_pcm, target_end, framerate, sampwidth, n_channels, n_frames,
                config.silence_search_window, config.silence_window_ms,
            )
        splits.append(end)
        pos = end

    total_chunks = len(splits) - 1

    # Second pass: yield one chunk at a time
    for i in range(total_chunks):
        start_byte = splits[i] * bytes_per_frame
        end_byte = splits[i + 1] * bytes_per_frame
        pcm_chunk = all_pcm[start_byte:end_byte]
        wav_bytes = _pcm_to_wav(pcm_chunk, n_channels, sampwidth, framerate)
        dur = (splits[i + 1] - splits[i]) / framerate
        logger.debug("Chunk %d/%d: %.1fs", i + 1, total_chunks, dur)
        yield i, total_chunks, wav_bytes

    del all_pcm


async def transcribe_chunk(
    chunk_bytes: bytes,
    chunk_name: str,
    client: httpx.AsyncClient,
    config: PipelineConfig,
    semaphore: asyncio.Semaphore,
) -> str:
    """Transcribe a single audio chunk with retry + exponential backoff."""
    url = f"{config.vllm_base_url}/v1/audio/transcriptions"
    last_exc: Exception | None = None

    for attempt in range(1, config.max_retries + 1):
        async with semaphore:
            try:
                resp = await client.post(
                    url,
                    files={"file": (chunk_name, chunk_bytes, "audio/wav")},
                    data={"model": config.model_name},
                    timeout=config.transcribe_timeout,
                )
                resp.raise_for_status()
                return resp.json().get("text", "")

            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < config.max_retries:
                    wait = config.retry_backoff_base ** attempt
                    logger.warning(
                        "Attempt %d/%d failed for %s: %s -- retrying in %.1fs",
                        attempt, config.max_retries, chunk_name, exc, wait,
                    )
                    await asyncio.sleep(wait)

    raise RuntimeError(
        f"Transcription failed for {chunk_name} after {config.max_retries} attempts"
    ) from last_exc
