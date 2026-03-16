"""
Summarization stage using a local Ollama LLM.

Treats the transcript as an interview and produces candidate insights:
  • overview       — short interview summary
  • strengths      — candidate strengths observed
  • concerns       — concerns or areas for improvement
  • recommendation — e.g. Strong hire, Hire, No hire, Needs more data
  • topics         — main topics discussed
  • action_items   — optional follow-ups
  • decisions      — optional decisions

The prompt instructs the model to respond ONLY with valid JSON; a fallback
parser handles cases where the model wraps its answer in markdown code fences.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

import httpx

from models.schemas import Segment, Summary

logger = logging.getLogger(__name__)

# Default Ollama endpoint and model
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3"


_SYSTEM_PROMPT = """You are an interview analysis assistant.
You receive an interview transcript and produce structured candidate insights as JSON.
Respond ONLY with a valid JSON object — no markdown, no code fences, no extra text.
"""

_USER_PROMPT_TEMPLATE = """Treat the following as an interview transcript. Analyse it and return a JSON object with these keys:
- "overview": a 2–4 sentence summary of the interview and how it went
- "strengths": an array of strings — specific strengths or positive signals from the candidate
- "concerns": an array of strings — concerns, red flags, or areas for improvement
- "recommendation": a single string — one of: "Strong hire", "Hire", "No hire", "Needs more data" (or similar)
- "topics": an array of strings — main topics or skills discussed
- "action_items": (optional) array of strings — follow-up actions if any
- "decisions": (optional) array of strings — decisions reached if any

Transcript:
{transcript}
"""


def summarize(
    segments: list[Segment],
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.2,
    timeout_seconds: int = 120,
) -> Summary:
    """Summarize a list of transcript segments using a local Ollama model.

    Args:
        segments:         Cleaned transcript segments to summarize.
        model:            Ollama model name (e.g. "llama3", "mistral").
        base_url:         Ollama API base URL.
        temperature:      LLM sampling temperature (lower = more deterministic).
        timeout_seconds:  HTTP request timeout.

    Returns:
        :class:`Summary` with overview, strengths, concerns, recommendation, topics, etc.

    Raises:
        RuntimeError: if Ollama is unreachable or returns a non-200 response.
    """
    transcript_text = _format_transcript(segments)

    if not transcript_text.strip():
        logger.warning("Summarizer received empty transcript — returning empty summary.")
        return Summary(
            overview="No transcript content available.",
            action_items=[],
            decisions=[],
            topics=[],
            strengths=[],
            concerns=[],
            recommendation="",
        )

    user_message = _USER_PROMPT_TEMPLATE.format(transcript=transcript_text)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }

    logger.info("Sending transcript to Ollama model '%s' for summarization …", model)
    try:
        response = httpx.post(
            f"{base_url}/api/chat",
            json=payload,
            timeout=timeout_seconds,
        )
        response.raise_for_status()
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {base_url}. "
            "Make sure Ollama is running: https://ollama.ai"
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Ollama returned {exc.response.status_code}: {exc.response.text}"
        ) from exc

    raw_content: str = response.json()["message"]["content"]
    logger.info("Ollama response received. Parsing JSON …")

    summary_dict = _parse_json_response(raw_content)
    return Summary(
        overview=summary_dict.get("overview", ""),
        action_items=_ensure_list(summary_dict.get("action_items", [])),
        decisions=_ensure_list(summary_dict.get("decisions", [])),
        topics=_ensure_list(summary_dict.get("topics", [])),
        strengths=_ensure_list(summary_dict.get("strengths", [])),
        concerns=_ensure_list(summary_dict.get("concerns", [])),
        recommendation=str(summary_dict.get("recommendation", "")).strip(),
    )


async def summarize_async(
    segments: list[Segment],
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.2,
    timeout_seconds: int = 120,
) -> Summary:
    """Async variant of :func:`summarize` for use inside FastAPI route handlers."""
    transcript_text = _format_transcript(segments)

    if not transcript_text.strip():
        return Summary(
            overview="No transcript content available.",
            strengths=[],
            concerns=[],
            recommendation="",
        )

    user_message = _USER_PROMPT_TEMPLATE.format(transcript=transcript_text)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }

    logger.info("(async) Sending transcript to Ollama model '%s' …", model)
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        try:
            response = await client.post(f"{base_url}/api/chat", json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {base_url}. "
                "Make sure Ollama is running: https://ollama.ai"
            ) from exc

    raw_content = response.json()["message"]["content"]
    summary_dict = _parse_json_response(raw_content)

    return Summary(
        overview=summary_dict.get("overview", ""),
        action_items=_ensure_list(summary_dict.get("action_items", [])),
        decisions=_ensure_list(summary_dict.get("decisions", [])),
        topics=_ensure_list(summary_dict.get("topics", [])),
        strengths=_ensure_list(summary_dict.get("strengths", [])),
        concerns=_ensure_list(summary_dict.get("concerns", [])),
        recommendation=str(summary_dict.get("recommendation", "")).strip(),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _format_transcript(segments: list[Segment]) -> str:
    """Format segments into a readable transcript for the LLM prompt."""
    lines: list[str] = []
    for seg in segments:
        speaker = seg.speaker or "SPEAKER"
        lines.append(f"[{seg.start:.1f}s] {speaker}: {seg.text}")
    return "\n".join(lines)


def _parse_json_response(content: str) -> dict:
    """Parse the LLM's response, handling markdown code fence wrapping."""
    content = content.strip()

    # Strip ```json ... ``` or ``` ... ``` wrappers
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
    if fence_match:
        content = fence_match.group(1)

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Last resort: try to find first {...} block
        brace_match = re.search(r"\{[\s\S]+\}", content)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except json.JSONDecodeError:
                pass

    logger.warning("Could not parse LLM response as JSON. Returning raw text as overview.")
    return {
        "overview": content,
        "action_items": [],
        "decisions": [],
        "topics": [],
        "strengths": [],
        "concerns": [],
        "recommendation": "",
    }


def _ensure_list(value) -> list[str]:
    """Normalise summary field to list[str]."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value] if value else []
    return []
