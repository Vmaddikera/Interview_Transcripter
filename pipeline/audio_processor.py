"""
Audio pre-processing stage.

Converts any input format to a normalized 16 kHz mono WAV that is required
by both WhisperX and pyannote.audio.  Uses ffmpeg via the ffmpeg-python
bindings for broad format support (mp3, m4a, ogg, flac, opus, mp4 video …).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import ffmpeg
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Target audio spec demanded by ASR / diarization models
TARGET_SR = 16_000
TARGET_CHANNELS = 1


def normalize_audio(
    input_path: str | Path,
    output_path: str | Path | None = None,
    sample_rate: int = TARGET_SR,
) -> Path:
    """Convert *input_path* to a 16 kHz mono PCM WAV file.

    Args:
        input_path:   Path to any audio/video file ffmpeg can read.
        output_path:  Destination WAV path.  If *None* a temp file is created.
        sample_rate:  Target sample rate (default 16 000 Hz).

    Returns:
        Path to the output WAV file.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = Path(tmp.name)
        tmp.close()
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Normalizing audio: %s → %s", input_path, output_path)

    try:
        (
            ffmpeg
            .input(str(input_path))
            .output(
                str(output_path),
                ar=sample_rate,       # resample to target rate
                ac=TARGET_CHANNELS,   # mono
                acodec="pcm_s16le",   # 16-bit signed little-endian PCM
                f="wav",
            )
            .overwrite_output()
            .run(quiet=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
        raise RuntimeError(f"ffmpeg failed for {input_path}: {stderr}") from exc

    logger.info("Audio normalized → %s (%.1f s)", output_path, get_duration(output_path))
    return output_path


def load_audio_array(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file into a float32 numpy array.

    Returns:
        Tuple of (audio_array, sample_rate).
        audio_array is shape (n_samples,) with values in [-1, 1].
    """
    wav_path = Path(wav_path)
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # mix down to mono just in case
    return audio, sr


def get_duration(wav_path: str | Path) -> float:
    """Return duration in seconds for a WAV file."""
    wav_path = Path(wav_path)
    try:
        probe = ffmpeg.probe(str(wav_path))
        duration = float(probe["format"]["duration"])
        return duration
    except Exception:
        # Fallback: use soundfile
        info = sf.info(str(wav_path))
        return info.duration


def split_audio_chunks(
    audio: np.ndarray,
    sample_rate: int,
    chunk_seconds: float,
) -> list[np.ndarray]:
    """Split a 1-D audio array into fixed-length chunks.

    The last chunk is zero-padded to *chunk_seconds* length.
    """
    chunk_samples = int(chunk_seconds * sample_rate)
    chunks: list[np.ndarray] = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        chunks.append(chunk)
    return chunks


def pcm_bytes_to_array(raw_bytes: bytes, sample_rate: int = TARGET_SR) -> np.ndarray:
    """Convert raw 16-bit PCM bytes (from WebSocket) to float32 numpy array."""
    audio_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32768.0


def cleanup_temp_file(path: str | Path) -> None:
    """Silently remove a temporary file."""
    try:
        os.unlink(str(path))
    except OSError:
        pass
