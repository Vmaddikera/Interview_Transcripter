"""
Speaker diarization stage using pyannote.audio via WhisperX.

WhisperX exposes pyannote through ``whisperx.DiarizationPipeline``, which
handles authentication and model loading in one call.

A HuggingFace token with accepted model terms is required:
  • pyannote/speaker-diarization-3.1
  • pyannote/segmentation-3.0

Set it in config.yaml (diarization.huggingface_token) or the HF_TOKEN
environment variable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Singleton ─────────────────────────────────────────────────────────────────

_diarization_pipeline = None
_loaded_token: Optional[str] = None


def _resolve_token(token: Optional[str]) -> Optional[str]:
    """Return token from argument, then env var, then None."""
    if token:
        return token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


def load_pipeline(
    hf_token: Optional[str] = None,
    device: str = "cpu",
) -> None:
    """Pre-load the diarization pipeline.

    Args:
        hf_token:  HuggingFace access token.  Reads HF_TOKEN env var as fallback.
        device:    "cpu" or "cuda".
    """
    global _diarization_pipeline, _loaded_token
    import whisperx  # deferred

    token = _resolve_token(hf_token)
    if not token:
        raise ValueError(
            "A HuggingFace token is required for diarization. "
            "Set diarization.huggingface_token in config.yaml or export HF_TOKEN."
        )

    if _diarization_pipeline is not None and _loaded_token == token:
        logger.debug("Diarization pipeline already loaded.")
        return

    logger.info("Loading pyannote diarization pipeline …")
    _diarization_pipeline = whisperx.DiarizationPipeline(
        use_auth_token=token,
        device=device,
    )
    _loaded_token = token
    logger.info("Diarization pipeline loaded.")


def diarize(
    audio: np.ndarray | str | Path,
    sample_rate: int = 16_000,
    hf_token: Optional[str] = None,
    device: str = "cpu",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> object:
    """Run speaker diarization on audio.

    Args:
        audio:        Float32 numpy array (1-D, 16 kHz) *or* path to WAV file.
        sample_rate:  Sample rate of the numpy array input.
        hf_token:     HuggingFace token.
        device:       "cpu" or "cuda".
        min_speakers: Minimum number of speakers hint (None = auto).
        max_speakers: Maximum number of speakers hint (None = auto).

    Returns:
        pyannote ``Annotation`` object (diarization result) that can be passed
        directly to :func:`pipeline.aligner.assign_speakers`.
    """
    import whisperx  # deferred

    load_pipeline(hf_token=hf_token, device=device)

    if isinstance(audio, (str, Path)):
        import soundfile as sf
        audio_array, sr = sf.read(str(audio), dtype="float32", always_2d=False)
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
    else:
        audio_array = audio
        sr = sample_rate

    logger.info("Running diarization (min_speakers=%s, max_speakers=%s) …", min_speakers, max_speakers)

    kwargs: dict = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    diarization_result = _diarization_pipeline(
        {"waveform": _to_tensor(audio_array), "sample_rate": sr},
        **kwargs,
    )

    logger.info("Diarization complete.")
    return diarization_result


def _to_tensor(audio: np.ndarray):
    """Convert float32 numpy array to 2-D torch tensor [1, n_samples]."""
    import torch
    return torch.from_numpy(audio).unsqueeze(0)


def unload_pipeline() -> None:
    """Release diarization pipeline from memory."""
    global _diarization_pipeline, _loaded_token
    _diarization_pipeline = None
    _loaded_token = None
    logger.info("Diarization pipeline unloaded.")
