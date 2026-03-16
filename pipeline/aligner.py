"""
Speaker-to-word alignment stage.

Takes the word-level WhisperX result and the pyannote diarization annotation
and merges them using ``whisperx.assign_word_speakers``.  The output is a
list of :class:`models.schemas.Segment` objects with speaker labels attached.
"""

from __future__ import annotations

import logging
from typing import Optional

from models.schemas import Segment, WordTimestamp

logger = logging.getLogger(__name__)


def assign_speakers(
    whisperx_result: dict,
    diarization_result,
) -> list[Segment]:
    """Merge diarization speaker labels onto WhisperX word-level segments.

    Args:
        whisperx_result:    The dict returned by :func:`pipeline.transcriber.transcribe`.
                            Must contain ``"segments"`` with ``"words"`` sub-lists.
        diarization_result: The pyannote ``Annotation`` returned by
                            :func:`pipeline.diarizer.diarize`.

    Returns:
        List of :class:`Segment` objects with ``speaker``, ``start``, ``end``,
        ``text``, and ``words`` populated.
    """
    import whisperx  # deferred

    logger.info("Assigning speaker labels to word segments …")

    speaker_result = whisperx.assign_word_speakers(
        diarization_result,
        whisperx_result,
    )

    raw_segments = speaker_result.get("segments", [])
    segments: list[Segment] = []

    for raw in raw_segments:
        words = [
            WordTimestamp(
                word=w.get("word", ""),
                start=w.get("start", 0.0),
                end=w.get("end", 0.0),
                score=w.get("score"),
                speaker=w.get("speaker"),
            )
            for w in raw.get("words", [])
        ]
        segment = Segment(
            speaker=raw.get("speaker"),
            start=raw.get("start", 0.0),
            end=raw.get("end", 0.0),
            text=raw.get("text", "").strip(),
            words=words if words else None,
        )
        segments.append(segment)

    logger.info("Speaker assignment complete: %d segments.", len(segments))
    return segments


def merge_short_segments(
    segments: list[Segment],
    min_duration: float = 0.5,
    same_speaker_gap: float = 1.5,
) -> list[Segment]:
    """Merge very short consecutive segments from the same speaker.

    This reduces fragmentation caused by filler words or brief pauses being
    treated as separate diarization turns.

    Args:
        segments:          Input segments (must be sorted by ``start``).
        min_duration:      Segments shorter than this (seconds) are merge candidates.
        same_speaker_gap:  Maximum gap (seconds) between segments of the same speaker
                           that should be joined.

    Returns:
        Merged segment list.
    """
    if not segments:
        return segments

    merged: list[Segment] = [segments[0].model_copy(deep=True)]

    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        same_speaker = prev.speaker == seg.speaker

        should_merge = (
            same_speaker
            and gap <= same_speaker_gap
            and (prev.end - prev.start < min_duration or seg.end - seg.start < min_duration)
        )

        if should_merge:
            # Extend previous segment
            prev.end = seg.end
            prev.text = (prev.text + " " + seg.text).strip()
            if prev.words is not None and seg.words is not None:
                prev.words = prev.words + seg.words
        else:
            merged.append(seg.model_copy(deep=True))

    return merged


def segments_from_whisperx_only(whisperx_result: dict) -> list[Segment]:
    """Build segments from WhisperX result alone (no diarization).

    Used as a fallback when diarization is disabled or fails.
    Speaker labels will be ``None``.
    """
    segments: list[Segment] = []
    for raw in whisperx_result.get("segments", []):
        words = [
            WordTimestamp(
                word=w.get("word", ""),
                start=w.get("start", 0.0),
                end=w.get("end", 0.0),
                score=w.get("score"),
            )
            for w in raw.get("words", [])
        ]
        segment = Segment(
            speaker=None,
            start=raw.get("start", 0.0),
            end=raw.get("end", 0.0),
            text=raw.get("text", "").strip(),
            words=words if words else None,
        )
        segments.append(segment)
    return segments
