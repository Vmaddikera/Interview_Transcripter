from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────


class SourceType(str, Enum):
    uploaded_audio = "uploaded_audio"
    live_stream = "live_stream"


class ProcessingStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"


# ── Transcript building blocks ───────────────────────────────────────────────


class WordTimestamp(BaseModel):
    word: str
    start: float = Field(..., description="Word start time in seconds")
    end: float = Field(..., description="Word end time in seconds")
    score: Optional[float] = Field(None, description="Alignment confidence score")
    speaker: Optional[str] = None


class Segment(BaseModel):
    speaker: Optional[str] = Field(None, description="Speaker label e.g. SPEAKER_00")
    start: float = Field(..., description="Segment start time in seconds")
    end: float = Field(..., description="Segment end time in seconds")
    text: str = Field(..., description="Transcribed text for this segment")
    words: Optional[list[WordTimestamp]] = Field(
        None, description="Word-level timestamps (populated after alignment)"
    )


# ── Summary ──────────────────────────────────────────────────────────────────


class Summary(BaseModel):
    overview: str = Field("", description="High-level summary of the interview")
    action_items: list[str] = Field(
        default_factory=list, description="List of concrete action items"
    )
    decisions: list[str] = Field(
        default_factory=list, description="Key decisions made during the meeting"
    )
    topics: list[str] = Field(
        default_factory=list, description="Main topics discussed"
    )
    strengths: list[str] = Field(
        default_factory=list, description="Candidate strengths observed"
    )
    concerns: list[str] = Field(
        default_factory=list, description="Concerns or areas for improvement"
    )
    recommendation: str = Field(
        "", description="Hiring recommendation e.g. Strong hire, Hire, No hire"
    )


# ── Full meeting transcript ──────────────────────────────────────────────────


class MeetingTranscript(BaseModel):
    meeting_id: str
    source_type: SourceType = SourceType.uploaded_audio
    language: Optional[str] = Field(None, description="Detected or specified language code")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    duration_seconds: Optional[float] = None
    status: ProcessingStatus = ProcessingStatus.completed
    segments: list[Segment] = Field(default_factory=list)
    summary: Optional[Summary] = None
    error: Optional[str] = Field(None, description="Error message if processing failed")

    def to_plain_text(self) -> str:
        """Concatenate all segment texts into a single transcript string."""
        lines = []
        for seg in self.segments:
            speaker = seg.speaker or "UNKNOWN"
            lines.append(f"[{seg.start:.1f}s] {speaker}: {seg.text}")
        return "\n".join(lines)

    def speakers(self) -> list[str]:
        """Return sorted unique speaker labels."""
        return sorted({seg.speaker for seg in self.segments if seg.speaker})


# ── API request / response models ────────────────────────────────────────────


class UploadResponse(BaseModel):
    meeting_id: str
    status: ProcessingStatus
    message: str


class ProcessingStatusResponse(BaseModel):
    meeting_id: str
    status: ProcessingStatus
    message: str


class MeetingListItem(BaseModel):
    meeting_id: str
    source_type: SourceType
    language: Optional[str]
    created_at: datetime
    duration_seconds: Optional[float]
    status: ProcessingStatus
    segment_count: int
    has_summary: bool
