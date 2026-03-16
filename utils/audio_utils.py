"""
Miscellaneous audio helper utilities.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS: set[str] = {
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus",
    ".aac", ".wma", ".mp4", ".mkv", ".mov", ".avi", ".webm",
}


def is_supported_audio(filename: str | Path) -> bool:
    """Return True if *filename* has an extension recognised by ffmpeg."""
    suffix = Path(filename).suffix.lower()
    return suffix in SUPPORTED_AUDIO_EXTENSIONS


def safe_filename(filename: str) -> str:
    """Sanitize an uploaded filename to avoid path traversal issues."""
    return Path(filename).name


def guess_mime_type(path: str | Path) -> str:
    """Guess MIME type of *path*; returns 'application/octet-stream' as fallback."""
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def format_duration(seconds: float) -> str:
    """Format seconds into a human-readable string, e.g. '1h 23m 45s'."""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"
