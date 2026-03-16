"""
ASR stage using WhisperX.

WhisperX wraps OpenAI Whisper with:
  - word-level timestamps via forced alignment
  - VAD-based chunking for long-form audio
  - tight integration with pyannote diarization

Both the main ASR model and the alignment model are loaded once per process
and reused across requests.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Lazy singletons ───────────────────────────────────────────────────────────

_asr_model = None
_align_model = None
_align_metadata = None
_loaded_model_size: Optional[str] = None
_loaded_language: Optional[str] = None


def load_models(
    model_size: str = "large-v2",
    device: str = "cpu",
    compute_type: str = "int8",
    language: Optional[str] = None,
) -> None:
    """Pre-load WhisperX ASR and alignment models into memory.

    Safe to call multiple times — skips loading if already loaded with the
    same configuration.
    """
    global _asr_model, _align_model, _align_metadata
    global _loaded_model_size, _loaded_language

    import whisperx  # deferred — heavy import

    if _asr_model is not None and _loaded_model_size == model_size:
        logger.debug("WhisperX ASR model already loaded (%s).", model_size)
    else:
        logger.info("Loading WhisperX ASR model: %s on %s [%s] …", model_size, device, compute_type)
        _asr_model = whisperx.load_model(
            model_size,
            device=device,
            compute_type=compute_type,
            language=language,
        )
        _loaded_model_size = model_size
        logger.info("WhisperX ASR model loaded.")

    align_lang = language or "en"
    if _align_model is not None and _loaded_language == align_lang:
        logger.debug("WhisperX alignment model already loaded (%s).", align_lang)
    else:
        logger.info("Loading WhisperX alignment model for language: %s …", align_lang)
        _align_model, _align_metadata = whisperx.load_align_model(
            language_code=align_lang,
            device=device,
        )
        _loaded_language = align_lang
        logger.info("WhisperX alignment model loaded.")


def transcribe(
    audio: np.ndarray | str | Path,
    sample_rate: int = 16_000,
    language: Optional[str] = None,
    batch_size: int = 8,
    device: str = "cpu",
    compute_type: str = "int8",
    model_size: str = "large-v2",
    skip_align: bool = False,
) -> dict:
    """Transcribe audio and return word-level timestamped segments.

    Args:
        audio:        Float32 numpy array *or* a path to a WAV/audio file.
        sample_rate:  Sample rate of the audio (should be 16 000 Hz).
        language:     ISO 639-1 language code.  None = auto-detect.
        batch_size:   WhisperX inference batch size.
        device:       "cpu" or "cuda".
        compute_type: "int8" (CPU) or "float16" (GPU).
        model_size:   Whisper model variant.

    Returns:
        WhisperX result dict with keys:
            - "segments": list of segment dicts with "start", "end", "text", "words"
            - "language": detected language code
    """
    import whisperx  # deferred — heavy import

    # Ensure models are ready
    load_models(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        language=language,
    )

    # Accept either a numpy array or a file path
    if isinstance(audio, (str, Path)):
        audio = whisperx.load_audio(str(audio))

    logger.info("Running WhisperX transcription …")
    result = _asr_model.transcribe(audio, batch_size=batch_size, language=language)
    detected_language = result.get("language", language or "en")
    logger.info("Transcription complete. Detected language: %s", detected_language)

    # Reload alignment model if language changed
    global _align_model, _align_metadata, _loaded_language
    if detected_language != _loaded_language:
        logger.info("Reloading alignment model for detected language: %s", detected_language)
        _align_model, _align_metadata = whisperx.load_align_model(
            language_code=detected_language,
            device=device,
        )
        _loaded_language = detected_language

    if skip_align:
        result["language"] = detected_language
        logger.info("Alignment skipped (live mode). %d segments.", len(result.get("segments", [])))
        return result

    logger.info("Running word-level alignment …")
    aligned = whisperx.align(
        result["segments"],
        _align_model,
        _align_metadata,
        audio,
        device=device,
        return_char_alignments=False,
    )
    aligned["language"] = detected_language
    logger.info("Alignment complete. %d segments.", len(aligned.get("segments", [])))
    return aligned


def unload_models() -> None:
    """Free ASR and alignment models from memory."""
    global _asr_model, _align_model, _align_metadata
    global _loaded_model_size, _loaded_language
    _asr_model = None
    _align_model = None
    _align_metadata = None
    _loaded_model_size = None
    _loaded_language = None
    logger.info("WhisperX models unloaded.")
