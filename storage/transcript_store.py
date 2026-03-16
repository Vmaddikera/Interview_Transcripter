"""
Transcript persistence layer.

Stores and retrieves :class:`models.schemas.MeetingTranscript` objects as
JSON files under ``data/transcripts/``.  Each meeting is a single file named
``<meeting_id>.json``.

All I/O methods have both sync and async variants to serve both background
processing jobs and FastAPI route handlers.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiofiles

from models.schemas import MeetingListItem, MeetingTranscript, ProcessingStatus, SourceType

logger = logging.getLogger(__name__)

DEFAULT_TRANSCRIPTS_DIR = Path("data/transcripts")


class TranscriptStore:
    """JSON-file-backed meeting transcript store."""

    def __init__(self, base_dir: str | Path = DEFAULT_TRANSCRIPTS_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ── Path helpers ──────────────────────────────────────────────────────────

    def _path(self, meeting_id: str) -> Path:
        return self.base_dir / f"{meeting_id}.json"

    # ── ID generation ─────────────────────────────────────────────────────────

    @staticmethod
    def generate_id(prefix: str = "meeting") -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    # ── Synchronous API ───────────────────────────────────────────────────────

    def save(self, transcript: MeetingTranscript) -> Path:
        """Persist *transcript* to disk and return its file path."""
        path = self._path(transcript.meeting_id)
        data = transcript.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.debug("Saved transcript → %s", path)
        return path

    def load(self, meeting_id: str) -> MeetingTranscript:
        """Load and return a transcript by ID.

        Raises:
            FileNotFoundError: if no transcript with *meeting_id* exists.
        """
        path = self._path(meeting_id)
        if not path.exists():
            raise FileNotFoundError(f"No transcript found for meeting_id={meeting_id!r}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return MeetingTranscript.model_validate(data)

    def exists(self, meeting_id: str) -> bool:
        return self._path(meeting_id).exists()

    def delete(self, meeting_id: str) -> bool:
        """Delete a transcript.  Returns True if it existed, False otherwise."""
        path = self._path(meeting_id)
        if path.exists():
            path.unlink()
            logger.debug("Deleted transcript %s", meeting_id)
            return True
        return False

    def list_all(self) -> list[MeetingListItem]:
        """Return summary metadata for every stored meeting, newest first."""
        items: list[MeetingListItem] = []
        for json_file in sorted(self.base_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                transcript = MeetingTranscript.model_validate(data)
                items.append(_to_list_item(transcript))
            except Exception as exc:
                logger.warning("Could not parse transcript file %s: %s", json_file, exc)
        return items

    def update_status(self, meeting_id: str, status: ProcessingStatus, error: Optional[str] = None) -> None:
        """Update only the status (and optionally error) field of a stored transcript."""
        transcript = self.load(meeting_id)
        transcript.status = status
        if error is not None:
            transcript.error = error
        self.save(transcript)

    # ── Async API ─────────────────────────────────────────────────────────────

    async def save_async(self, transcript: MeetingTranscript) -> Path:
        """Async variant of :meth:`save`."""
        path = self._path(transcript.meeting_id)
        data = json.dumps(transcript.model_dump(mode="json"), indent=2, ensure_ascii=False)
        async with aiofiles.open(path, "w", encoding="utf-8") as fh:
            await fh.write(data)
        logger.debug("(async) Saved transcript → %s", path)
        return path

    async def load_async(self, meeting_id: str) -> MeetingTranscript:
        """Async variant of :meth:`load`."""
        path = self._path(meeting_id)
        if not path.exists():
            raise FileNotFoundError(f"No transcript found for meeting_id={meeting_id!r}")
        async with aiofiles.open(path, "r", encoding="utf-8") as fh:
            content = await fh.read()
        return MeetingTranscript.model_validate(json.loads(content))

    async def update_status_async(
        self,
        meeting_id: str,
        status: ProcessingStatus,
        error: Optional[str] = None,
    ) -> None:
        """Async variant of :meth:`update_status`."""
        transcript = await self.load_async(meeting_id)
        transcript.status = status
        if error is not None:
            transcript.error = error
        await self.save_async(transcript)


# ── Module-level default store instance ──────────────────────────────────────

_default_store: Optional[TranscriptStore] = None


def get_store(base_dir: Optional[str | Path] = None) -> TranscriptStore:
    """Return (and lazily create) the module-level default :class:`TranscriptStore`."""
    global _default_store
    if _default_store is None:
        _default_store = TranscriptStore(base_dir or DEFAULT_TRANSCRIPTS_DIR)
    return _default_store


# ── Helpers ───────────────────────────────────────────────────────────────────


def _to_list_item(transcript: MeetingTranscript) -> MeetingListItem:
    return MeetingListItem(
        meeting_id=transcript.meeting_id,
        source_type=transcript.source_type,
        language=transcript.language,
        created_at=transcript.created_at,
        duration_seconds=transcript.duration_seconds,
        status=transcript.status,
        segment_count=len(transcript.segments),
        has_summary=transcript.summary is not None,
    )
