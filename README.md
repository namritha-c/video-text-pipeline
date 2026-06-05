# Video-to-Text Transcription Pipeline

Batch-transcribe video files to markdown using a vllm-served Whisper model.
Extracts audio with ffmpeg, chunks it at silence boundaries, and fires all
chunks concurrently at the vllm server for maximum throughput.

## Setup

### Prerequisites

- Python 3.10+
- ffmpeg installed on your system
  - **Linux:** `sudo apt install ffmpeg`
  - **macOS:** `brew install ffmpeg`
- A vllm server running a Whisper model (e.g. `openai/whisper-large-v3`)

### Install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

1. Edit `config.py` to set your vllm server URL, model name, and folder paths.
2. Place `.mp4` video files in the `input_folder/`.
3. Run:

```bash
source venv/bin/activate
python main.py
```

Output `.md` files appear in the configured output folder, one per video, using
the same filename stem (e.g. `lecture_01.mp4` becomes `lecture_01.md`).

## Configuration

All settings live in `config.py`. There are no command-line arguments -- edit
the file directly.

| Parameter                | Default                        | Description                                              |
|--------------------------|--------------------------------|----------------------------------------------------------|
| `vllm_base_url`          | `http://192.168.1.50:10001`    | Base URL of the vllm server                              |
| `model_name`             | `openai/whisper-large-v3`      | Model name served by vllm                                |
| `input_folder`           | `input_folder`                 | Directory containing video files                         |
| `output_folder`          | `output_folder-whisper-large-v3` | Directory for output `.md` transcriptions              |
| `audio_cache_folder`     | `audio_cache`                  | Directory to cache extracted audio WAVs                  |
| `max_extract_workers`    | `4`                            | Parallel ffmpeg extraction processes                     |
| `max_concurrent_requests`| `500`                          | Max concurrent HTTP requests to vllm                     |
| `audio_sample_rate`      | `16000`                        | Audio sample rate in Hz                                  |
| `audio_channels`         | `1`                            | Mono audio                                               |
| `video_extensions`       | `(".mp4",)`                    | Video file extensions to look for                        |
| `chunk_duration`         | `25`                           | Target chunk length in seconds                           |
| `silence_search_window`  | `3.0`                          | Seconds to search around the chunk boundary for silence  |
| `silence_window_ms`      | `50`                           | RMS analysis window size in milliseconds                 |
| `overwrite`              | `False`                        | If `True`, re-transcribe even if output already exists   |
| `transcribe_timeout`     | `300.0`                        | HTTP timeout per chunk request (seconds)                 |
| `max_retries`            | `5`                            | Retry attempts per chunk on failure                      |
| `retry_backoff_base`     | `2.0`                          | Exponential backoff base (wait = base^attempt seconds)   |

## Pipeline Flow

The pipeline has two stages with multiple checkpoints. If a run is interrupted
at any point, re-running picks up where it left off without repeating work.

```
input_folder/               audio_cache/                output_folder/
  video_1.mp4  ──extract──>  video_1.wav  ──transcribe──>  video_1.md
  video_2.mp4  ──extract──>  video_2.wav  ──transcribe──>  video_2.md
  video_3.mp4  ──extract──>  video_3.wav  ──transcribe──>  video_3.md
               (skip if         (skip if
                WAV exists)       .md exists)
```

### Stage 1: Audio Extraction

1. Scan `input_folder/` for `.mp4` files.
2. Check `output_folder/` for existing `.md` files -- skip videos that are
   already fully transcribed (set difference on filenames).
3. For each pending video, check `audio_cache/` for an existing `.wav` file.
   If found, skip extraction entirely.
4. Extract audio using `ffmpeg-python` (16kHz mono WAV). Up to
   `max_extract_workers` extractions run in parallel.
5. Extracted WAVs are saved in `audio_cache/` and persist across runs.

### Stage 2: Transcription

1. Each WAV is split into ~25-second chunks using silence-aware splitting.
   The splitter scans a +/-3s window around each cut point and picks the
   quietest spot (lowest RMS amplitude), so cuts land on natural pauses
   instead of mid-word.
2. ALL chunks from ALL videos are fired concurrently to the vllm server,
   bounded by a global semaphore (`max_concurrent_requests = 500`).
3. Each chunk has its own retry logic -- if a request fails, it retries up
   to `max_retries` times with exponential backoff. Other chunks continue
   unaffected.
4. Once all chunks for a video succeed, the text fragments are joined in
   order and saved as a single `.md` file.
5. If any chunk for a video fails all retries, that video is marked as
   failed. The cached audio is kept so you can retry without re-extracting.

### Checkpoints Summary

| Checkpoint              | What it checks                        | Effect                              |
|-------------------------|---------------------------------------|-------------------------------------|
| Output `.md` exists     | `output_folder/{stem}.md`             | Entire video skipped                |
| Cached `.wav` exists    | `audio_cache/{stem}.wav`              | Extraction skipped, goes to transcription |
| `overwrite = True`      | N/A                                   | All checkpoints bypassed            |

## Project Structure

```
Vedio_to_text/
  main.py            Entry point -- runs the pipeline
  config.py          All configurable parameters (edit this)
  extractor.py       Audio extraction using ffmpeg-python
  transcriber.py     Silence-aware chunking + vllm API client
  pipeline.py        Orchestrator: extraction -> transcription -> save
  test_pipeline.py   Mock test (runs without a live vllm server)
  requirements.txt   Python dependencies
  input_folder/      Place video files here
  output_folder*/    Transcription output (.md files)
  audio_cache/       Cached extracted audio (.wav files)
```
