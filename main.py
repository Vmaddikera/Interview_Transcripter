"""
SST Meeting Intelligence Platform — FastAPI entry point.

Start the server:
    python main.py
    # or
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Interactive API docs:
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# ── Ensure project root is on sys.path (needed when running as `python main.py`)
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.config import get_config
from api.recorded import router as recorded_router

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan: pre-load models on startup ─────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm ML models so the first request doesn't stall."""
    cfg = get_config()

    logger.info("=" * 60)
    logger.info("SST Meeting Intelligence Platform starting up …")
    logger.info("WhisperX model : %s on %s [%s]", cfg.whisperx.model_size, cfg.whisperx.device, cfg.whisperx.compute_type)
    logger.info("LLM            : %s @ %s", cfg.llm.model, cfg.llm.base_url)
    logger.info("Diarization    : %s", "enabled" if cfg.diarization.enabled else "disabled")
    logger.info("=" * 60)

    # Pre-load WhisperX ASR + alignment models (blocking but done once)
    try:
        from pipeline import transcriber
        transcriber.load_models(
            model_size=cfg.whisperx.model_size,
            device=cfg.whisperx.device,
            compute_type=cfg.whisperx.compute_type,
            language=cfg.whisperx.language,
        )
    except Exception as exc:
        logger.warning("Could not pre-load WhisperX models: %s. Will load on first request.", exc)

    # Pre-load Silero VAD
    try:
        from pipeline.vad import _load_model as _load_vad
        _load_vad()
    except Exception as exc:
        logger.warning("Could not pre-load Silero VAD: %s", exc)

    logger.info("Startup complete. API ready.")
    yield  # ← application runs here

    logger.info("Shutting down …")


# ── App factory ───────────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    cfg = get_config()

    app = FastAPI(
        title="SST Meeting Intelligence Platform",
        description=(
            "Local-first recording-to-text and interview analysis. "
            "Upload a recording → transcript + speaker diarization + candidate insights summary."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(recorded_router)

    # ── Health check ──────────────────────────────────────────────────────────
    @app.get("/health", tags=["System"])
    def health() -> JSONResponse:
        """Lightweight liveness probe."""
        return JSONResponse({"status": "ok", "version": "1.0.0"})

    @app.get("/", tags=["System"], include_in_schema=False)
    def root() -> FileResponse:
        """Serve the dashboard UI."""
        return FileResponse(_ROOT / "dashboard.html")

    return app


app = create_app()


# ── Dev entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = get_config()
    uvicorn.run(
        "main:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=False,  # set True for development; incompatible with pre-loaded models
        log_level="info",
    )
