"""
Voice Activity Detection using Silero VAD.

Silero VAD is loaded once as a module-level singleton so that the heavy
torch model import happens only on first use.  It is CPU-friendly and
ONNX-ready, making it well-suited for both batch and real-time processing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Singleton state ───────────────────────────────────────────────────────────

_vad_model: Optional[object] = None
_vad_utils: Optional[tuple] = None


def _load_model() -> tuple:
    """Lazily load Silero VAD model and its helper utilities."""
    global _vad_model, _vad_utils
    if _vad_model is None:
        logger.info("Loading Silero VAD model …")
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        _vad_model = model
        _vad_utils = utils
        logger.info("Silero VAD model loaded.")
    return _vad_model, _vad_utils


# ── Public data types ─────────────────────────────────────────────────────────


@dataclass
class SpeechSegment:
    start: float  # seconds
    end: float    # seconds

    @property
    def duration(self) -> float:
        return self.end - self.start


# ── Core detection logic ──────────────────────────────────────────────────────


def detect_speech(
    audio: np.ndarray,
    sample_rate: int = 16_000,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
    window_size_samples: int = 1536,
) -> list[SpeechSegment]:
    """Detect speech segments in a 1-D float32 audio array.

    Args:
        audio:                    Float32 audio array, shape (n_samples,), values in [-1, 1].
        sample_rate:              Must be 16 000 Hz (Silero requirement).
        threshold:                Speech probability threshold (0–1).
        min_speech_duration_ms:   Minimum speech segment length to keep.
        min_silence_duration_ms:  Minimum silence gap before splitting a segment.
        window_size_samples:      Analysis window size (96 ms at 16 kHz = 1536 samples).

    Returns:
        List of :class:`SpeechSegment` with start/end times in seconds.
    """
    model, utils = _load_model()
    get_speech_timestamps, _, _, _, _ = utils

    audio_tensor = torch.from_numpy(audio).float()

    timestamps = get_speech_timestamps(
        audio_tensor,
        model,
        sampling_rate=sample_rate,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        window_size_samples=window_size_samples,
        return_seconds=True,
    )

    return [SpeechSegment(start=t["start"], end=t["end"]) for t in timestamps]


def has_speech(
    audio: np.ndarray,
    sample_rate: int = 16_000,
    threshold: float = 0.5,
) -> bool:
    """Return True if any speech is detected in *audio*.

    Lightweight gate used by the live pipeline to skip silent chunks.
    """
    segments = detect_speech(audio, sample_rate=sample_rate, threshold=threshold)
    return len(segments) > 0


def collect_speech_audio(
    audio: np.ndarray,
    sample_rate: int = 16_000,
    threshold: float = 0.5,
    pad_ms: int = 200,
) -> np.ndarray:
    """Return a concatenation of only the speech portions of *audio*.

    Adds *pad_ms* of padding on each side of every detected segment to avoid
    clipping the first/last syllable.
    """
    segments = detect_speech(audio, sample_rate=sample_rate, threshold=threshold)
    if not segments:
        return np.array([], dtype=np.float32)

    pad_samples = int(pad_ms * sample_rate / 1000)
    chunks: list[np.ndarray] = []
    for seg in segments:
        start = max(0, int(seg.start * sample_rate) - pad_samples)
        end = min(len(audio), int(seg.end * sample_rate) + pad_samples)
        chunks.append(audio[start:end])

    return np.concatenate(chunks)


def reset_model() -> None:
    """Unload the VAD model from memory (useful for testing)."""
    global _vad_model, _vad_utils
    _vad_model = None
    _vad_utils = None
