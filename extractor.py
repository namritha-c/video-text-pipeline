import asyncio
import logging
from pathlib import Path

import ffmpeg

from config import PipelineConfig

logger = logging.getLogger(__name__)


async def extract_audio(
    video_path: Path,
    output_path: Path,
    config: PipelineConfig,
) -> Path:
    """Extract audio from a video file using ffmpeg-python.

    Runs the blocking ffmpeg call in a thread to stay async-friendly.
    """
    logger.info("Extracting audio: %s", video_path.name)

    def _run():
        (
            ffmpeg
            .input(str(video_path))
            .output(
                str(output_path),
                vn=None,
                ar=config.audio_sample_rate,
                ac=config.audio_channels,
                format="wav",
            )
            .overwrite_output()
            .run(quiet=True)
        )

    await asyncio.to_thread(_run)

    logger.info("Extracted audio: %s -> %s", video_path.name, output_path.name)
    return output_path
