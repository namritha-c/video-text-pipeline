from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    vllm_base_url: str = "http://192.168.1.50:8000"
    model_name: str = "openai/whisper-large-v3"

    input_folder: Path = field(default_factory=lambda: Path("input"))
    output_folder: Path = field(default_factory=lambda: Path("output_folder-whisper-large-v3"))
    audio_cache_folder: Path = field(default_factory=lambda: Path("audio_cache"))

    max_extract_workers: int = 4
    max_concurrent_requests: int = 500

    audio_sample_rate: int = 16000
    audio_channels: int = 1

    video_extensions: tuple[str, ...] = (".mp4",)

    chunk_duration: int = 25
    silence_search_window: float = 3.0
    silence_window_ms: int = 50

    overwrite: bool = False

    log_file: Path = field(default_factory=lambda: Path("pipeline.log"))

    transcribe_timeout: float = 300.0
    max_retries: int = 5
    retry_backoff_base: float = 2.0
