"""
Configuration loader.

Reads config.yaml from the project root and exposes a frozen dataclass
(``AppConfig``) that the rest of the application imports.  Defaults are
applied for every field so the app starts without a config file during
development / testing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

_CONFIG_FILE = Path(__file__).parent.parent / "config.yaml"


@dataclass
class WhisperXConfig:
    model_size: str = "large-v2"
    device: str = "cpu"
    compute_type: str = "int8"
    batch_size: int = 8
    language: Optional[str] = None


@dataclass
class VADConfig:
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 100
    window_size_samples: int = 1536


@dataclass
class DiarizationConfig:
    enabled: bool = True
    huggingface_token: str = ""
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None


@dataclass
class CleanerConfig:
    remove_fillers: bool = True
    filler_words: list[str] = field(default_factory=lambda: ["um", "uh", "hmm"])


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "llama3"
    temperature: float = 0.2
    timeout_seconds: int = 120


@dataclass
class StorageConfig:
    transcripts_dir: str = "data/transcripts"


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    temp_dir: str = "data/audio"


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:3000"])


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    whisperx: WhisperXConfig = field(default_factory=WhisperXConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    cleaner: CleanerConfig = field(default_factory=CleanerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    api: APIConfig = field(default_factory=APIConfig)

    def hf_token(self) -> Optional[str]:
        """Resolve HuggingFace token from config or environment variable."""
        token = self.diarization.huggingface_token
        if token:
            return token
        return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


def _deep_get(d: dict, *keys, default=None):
    """Safely traverse nested dict keys."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
        if cur is default:
            return default
    return cur


def load_config(config_file: Optional[Path] = None) -> AppConfig:
    """Load and parse config.yaml, falling back to defaults for missing keys."""
    cfg_path = config_file or _CONFIG_FILE
    raw: dict = {}

    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    wx = raw.get("whisperx", {})
    vad = raw.get("vad", {})
    diar = raw.get("diarization", {})
    cleaner = raw.get("cleaner", {})
    llm = raw.get("llm", {})
    storage = raw.get("storage", {})
    audio = raw.get("audio", {})
    api = raw.get("api", {})

    return AppConfig(
        audio=AudioConfig(
            sample_rate=audio.get("sample_rate", 16000),
            channels=audio.get("channels", 1),
            temp_dir=audio.get("temp_dir", "data/audio"),
        ),
        whisperx=WhisperXConfig(
            model_size=wx.get("model_size", "large-v2"),
            device=wx.get("device", "cpu"),
            compute_type=wx.get("compute_type", "int8"),
            batch_size=wx.get("batch_size", 8),
            language=wx.get("language"),
        ),
        vad=VADConfig(
            threshold=vad.get("threshold", 0.5),
            min_speech_duration_ms=vad.get("min_speech_duration_ms", 250),
            min_silence_duration_ms=vad.get("min_silence_duration_ms", 100),
            window_size_samples=vad.get("window_size_samples", 1536),
        ),
        diarization=DiarizationConfig(
            enabled=diar.get("enabled", True),
            huggingface_token=diar.get("huggingface_token", ""),
            min_speakers=diar.get("min_speakers"),
            max_speakers=diar.get("max_speakers"),
        ),
        cleaner=CleanerConfig(
            remove_fillers=cleaner.get("remove_fillers", True),
            filler_words=cleaner.get("filler_words", ["um", "uh", "hmm"]),
        ),
        llm=LLMConfig(
            base_url=llm.get("base_url", "http://localhost:11434"),
            model=llm.get("model", "llama3"),
            temperature=llm.get("temperature", 0.2),
            timeout_seconds=llm.get("timeout_seconds", 120),
        ),
        storage=StorageConfig(
            transcripts_dir=storage.get("transcripts_dir", "data/transcripts"),
        ),
        api=APIConfig(
            host=api.get("host", "0.0.0.0"),
            port=api.get("port", 8000),
            cors_origins=api.get("cors_origins", ["http://localhost:3000"]),
        ),
    )


# Module-level singleton
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Return the application config singleton."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
