"""
Mode A — Recorded meeting endpoints.

POST  /api/v1/recorded/upload              Upload an audio file and kick off processing
GET   /api/v1/recorded/                    List all stored meetings
GET   /api/v1/recorded/{meeting_id}        Return full transcript JSON
GET   /api/v1/recorded/{meeting_id}/summary  Return summary block only
DELETE /api/v1/recorded/{meeting_id}       Remove a meeting record

Processing is kicked off as a FastAPI background task so the upload endpoint
returns immediately with a meeting_id; the client can poll for status.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse

from models.schemas import (
    MeetingListItem,
    MeetingTranscript,
    ProcessingStatus,
    SourceType,
    Summary,
    UploadResponse,
)
from storage.transcript_store import TranscriptStore, get_store
from utils.audio_utils import is_supported_audio, safe_filename
from utils.config import get_config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/recorded", tags=["Mode A — Recorded"])


# ── Upload ────────────────────────────────────────────────────────────────────


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Audio or video file to transcribe"),
    language: Optional[str] = Query(None, description="Language hint (ISO 639-1). Auto-detected if omitted."),
    enable_diarization: bool = Query(True, description="Run speaker diarization"),
    enable_summary: bool = Query(True, description="Generate LLM summary"),
) -> UploadResponse:
    """Upload an audio file.  Processing runs in the background.

    Returns a ``meeting_id`` immediately.  Poll ``GET /{meeting_id}`` for status.
    """
    cfg = get_config()
    store = get_store(cfg.storage.transcripts_dir)

    filename = safe_filename(file.filename or "upload.bin")
    if not is_supported_audio(filename):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {Path(filename).suffix}. "
                   f"Supported: mp3, wav, m4a, ogg, flac, opus, mp4, mkv, mov, avi, webm.",
        )

    meeting_id = store.generate_id()

    # Save upload to a temporary file
    upload_dir = Path(cfg.audio.temp_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"{meeting_id}_{filename}"

    with temp_path.open("wb") as dest:
        shutil.copyfileobj(file.file, dest)

    # Create a stub transcript so the client can poll for status
    stub = MeetingTranscript(
        meeting_id=meeting_id,
        source_type=SourceType.uploaded_audio,
        language=language,
        status=ProcessingStatus.queued,
    )
    await store.save_async(stub)

    background_tasks.add_task(
        _process_recording,
        meeting_id=meeting_id,
        audio_path=temp_path,
        language=language,
        enable_diarization=enable_diarization,
        enable_summary=enable_summary,
        store=store,
        cfg=cfg,
    )

    return UploadResponse(
        meeting_id=meeting_id,
        status=ProcessingStatus.queued,
        message=f"Processing started for '{filename}'. Poll GET /api/v1/recorded/{meeting_id} for status.",
    )


# ── List ──────────────────────────────────────────────────────────────────────


@router.get("/", response_model=list[MeetingListItem])
def list_meetings() -> list[MeetingListItem]:
    """List all stored recordings (uploaded only), newest first."""
    cfg = get_config()
    store = get_store(cfg.storage.transcripts_dir)
    items = store.list_all()
    return [i for i in items if i.source_type == SourceType.uploaded_audio]


# ── Get full transcript ───────────────────────────────────────────────────────


@router.get("/{meeting_id}", response_model=MeetingTranscript)
async def get_transcript(meeting_id: str) -> MeetingTranscript:
    """Return the full transcript JSON for a meeting."""
    cfg = get_config()
    store = get_store(cfg.storage.transcripts_dir)
    try:
        return await store.load_async(meeting_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")


# ── Get summary only ──────────────────────────────────────────────────────────


@router.get("/{meeting_id}/summary", response_model=Summary)
async def get_summary(meeting_id: str) -> Summary:
    """Return the summary block for a meeting.

    Raises 404 if the meeting does not exist, and 409 if processing is not
    yet complete or no summary was generated.
    """
    cfg = get_config()
    store = get_store(cfg.storage.transcripts_dir)
    try:
        transcript = await store.load_async(meeting_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")

    if transcript.status != ProcessingStatus.completed:
        raise HTTPException(
            status_code=409,
            detail=f"Meeting is not yet complete (status: {transcript.status}).",
        )

    if transcript.summary is None:
        raise HTTPException(
            status_code=404,
            detail="No summary available for this meeting (summarization may have been skipped).",
        )

    return transcript.summary


# ── Delete ────────────────────────────────────────────────────────────────────


@router.delete("/{meeting_id}", status_code=204)
def delete_meeting(meeting_id: str) -> None:
    """Permanently delete a meeting transcript."""
    cfg = get_config()
    store = get_store(cfg.storage.transcripts_dir)
    if not store.delete(meeting_id):
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")


# ── Background processing pipeline ───────────────────────────────────────────


async def _process_recording(
    meeting_id: str,
    audio_path: Path,
    language: Optional[str],
    enable_diarization: bool,
    enable_summary: bool,
    store: TranscriptStore,
    cfg,
) -> None:
    """Full Mode A pipeline executed as a background task."""
    from pipeline import audio_processor, transcriber, diarizer, aligner, cleaner, summarizer

    logger.info("[%s] Pipeline started for %s", meeting_id, audio_path.name)

    await store.update_status_async(meeting_id, ProcessingStatus.processing)

    try:
        # 1. Normalize audio
        normalized_path = await asyncio.get_event_loop().run_in_executor(
            None,
            audio_processor.normalize_audio,
            audio_path,
            None,
            cfg.audio.sample_rate,
        )

        # 2. Get duration
        duration = audio_processor.get_duration(normalized_path)

        # 3. Transcribe (blocking — runs in thread pool)
        wx_result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: transcriber.transcribe(
                audio=normalized_path,
                sample_rate=cfg.audio.sample_rate,
                language=language or cfg.whisperx.language,
                batch_size=cfg.whisperx.batch_size,
                device=cfg.whisperx.device,
                compute_type=cfg.whisperx.compute_type,
                model_size=cfg.whisperx.model_size,
            ),
        )

        detected_language = wx_result.get("language", language or "en")

        # 4. Diarize + align or fallback
        if enable_diarization and cfg.diarization.enabled:
            try:
                audio_array, sr = audio_processor.load_audio_array(normalized_path)
                diarization_result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: diarizer.diarize(
                        audio=audio_array,
                        sample_rate=sr,
                        hf_token=cfg.hf_token(),
                        device=cfg.whisperx.device,
                        min_speakers=cfg.diarization.min_speakers,
                        max_speakers=cfg.diarization.max_speakers,
                    ),
                )
                segments = aligner.assign_speakers(wx_result, diarization_result)
            except Exception as exc:
                logger.warning("[%s] Diarization failed (%s) — falling back to no-speaker mode.", meeting_id, exc)
                segments = aligner.segments_from_whisperx_only(wx_result)
        else:
            segments = aligner.segments_from_whisperx_only(wx_result)

        # 5. Merge short fragments and clean
        segments = aligner.merge_short_segments(segments)
        segments = cleaner.clean_segments(
            segments,
            remove_fillers=cfg.cleaner.remove_fillers,
            filler_words=cfg.cleaner.filler_words,
        )

        # 6. Summarize
        summary = None
        if enable_summary:
            try:
                summary = await summarizer.summarize_async(
                    segments=segments,
                    model=cfg.llm.model,
                    base_url=cfg.llm.base_url,
                    temperature=cfg.llm.temperature,
                    timeout_seconds=cfg.llm.timeout_seconds,
                )
            except Exception as exc:
                logger.warning("[%s] Summarization failed: %s", meeting_id, exc)

        # 7. Persist completed transcript
        transcript = MeetingTranscript(
            meeting_id=meeting_id,
            source_type=SourceType.uploaded_audio,
            language=detected_language,
            duration_seconds=duration,
            status=ProcessingStatus.completed,
            segments=segments,
            summary=summary,
        )
        await store.save_async(transcript)
        logger.info("[%s] Pipeline complete. %d segments, summary=%s.", meeting_id, len(segments), summary is not None)

    except Exception as exc:
        logger.exception("[%s] Pipeline failed: %s", meeting_id, exc)
        await store.update_status_async(meeting_id, ProcessingStatus.failed, error=str(exc))
    finally:
        # Clean up temp files
        for path in (audio_path, locals().get("normalized_path")):
            if path and Path(path).exists() and Path(path) != audio_path:
                audio_processor.cleanup_temp_file(path)
