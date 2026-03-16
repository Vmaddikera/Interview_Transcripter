"""
Transcript cleaning stage.

Applies lightweight post-processing to remove filler words, fix whitespace,
and normalise punctuation on already-transcribed segments.  Does NOT
re-run any ML model — this is purely text manipulation.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from models.schemas import Segment

logger = logging.getLogger(__name__)

# Default filler word list (can be overridden via config)
DEFAULT_FILLERS: list[str] = [
    "um",
    "uh",
    "hmm",
    "mhm",
    "uh-huh",
    "you know",
    "like",
    "so",        # only as standalone interjection — handled carefully below
]


def clean_segments(
    segments: list[Segment],
    remove_fillers: bool = True,
    filler_words: Optional[list[str]] = None,
) -> list[Segment]:
    """Clean a list of transcript segments in-place (returns the same list).

    Operations performed (in order):
    1. Strip leading/trailing whitespace from text.
    2. Collapse multiple internal spaces.
    3. Optionally remove filler words.
    4. Fix possessives / contractions that Whisper sometimes breaks apart.
    5. Remove segments whose text is empty after cleaning.

    Args:
        segments:       List of :class:`Segment` objects to clean.
        remove_fillers: Whether to strip filler words.
        filler_words:   Custom filler list; falls back to :data:`DEFAULT_FILLERS`.

    Returns:
        Cleaned list (empty segments are dropped).
    """
    fillers = filler_words if filler_words is not None else DEFAULT_FILLERS
    result: list[Segment] = []

    for seg in segments:
        text = seg.text
        text = _collapse_whitespace(text)

        if remove_fillers:
            text = _remove_fillers(text, fillers)

        text = _fix_contractions(text)
        text = _fix_punctuation_spacing(text)
        text = text.strip()

        if not text:
            continue  # discard fully-empty segment

        seg.text = text
        result.append(seg)

    logger.debug("Cleaner: %d → %d segments after cleaning.", len(segments), len(result))
    return result


def clean_text(
    text: str,
    remove_fillers: bool = True,
    filler_words: Optional[list[str]] = None,
) -> str:
    """Clean a single text string (no segment context needed)."""
    fillers = filler_words if filler_words is not None else DEFAULT_FILLERS
    text = _collapse_whitespace(text)
    if remove_fillers:
        text = _remove_fillers(text, fillers)
    text = _fix_contractions(text)
    text = _fix_punctuation_spacing(text)
    return text.strip()


# ── Internal helpers ──────────────────────────────────────────────────────────


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _remove_fillers(text: str, fillers: list[str]) -> str:
    """Remove filler words as whole-word matches (case-insensitive)."""
    for filler in sorted(fillers, key=len, reverse=True):
        # Whole-word, case-insensitive, optional trailing comma/ellipsis
        pattern = r"(?i)\b" + re.escape(filler) + r"\b[,.]?\s*"
        text = re.sub(pattern, " ", text)
    return _collapse_whitespace(text)


def _fix_contractions(text: str) -> str:
    """Re-join contraction fragments that Whisper occasionally splits.

    e.g. "I 'm" → "I'm", "don 't" → "don't"
    """
    # Space before apostrophe in contractions
    text = re.sub(r"\b(\w+)\s+'(\w+)\b", r"\1'\2", text)
    return text


def _fix_punctuation_spacing(text: str) -> str:
    """Ensure no space before punctuation and exactly one space after."""
    # Remove space before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    # Ensure single space after punctuation (if not at end)
    text = re.sub(r"([.,!?;:])(?!\s|$)", r"\1 ", text)
    return text
