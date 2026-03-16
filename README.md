# SST — Interview Intelligence

A local-first **recording-to-text** and **interview analysis** platform. Upload an interview recording to get a full transcript with speaker diarization, timestamps, and a **candidate insights** summary (overview, strengths, concerns, recommendation).

| Feature | Input | Output |
|---------|-------|--------|
| **Recorded** | mp3 / wav / m4a / video | transcript, speaker separation, timestamps, candidate insights summary |

All processing runs locally. No audio ever leaves your machine.

---

## Prerequisites

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/download.html) installed and on `PATH`
- [Ollama](https://ollama.ai) running locally with a model pulled (e.g. `ollama pull llama3`)
- A [HuggingFace token](https://huggingface.co/settings/tokens) with access to:
  - [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure the platform
#    Edit config.yaml — at minimum set:
#      diarization.huggingface_token: "hf_..."
#      llm.model: "llama3"   (or whichever model you have pulled in Ollama)

# 4. Start the server
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.  
Interactive docs at `http://localhost:8000/docs`.

---

## Configuration

All settings live in [`config.yaml`](config.yaml). Key options:

| Section | Key | Description |
|---------|-----|-------------|
| `whisperx` | `model_size` | `tiny` / `base` / `small` / `medium` / `large-v2` |
| `whisperx` | `device` | `cpu` or `cuda` |
| `diarization` | `huggingface_token` | **Required** — your HF token |
| `llm` | `model` | Ollama model name (e.g. `llama3`, `mistral`) |

You can also set `HF_TOKEN` as an environment variable instead of putting it in `config.yaml`.

---

## API Reference

### Recorded (upload → transcript + insights)

```
POST   /api/v1/recorded/upload              Upload an audio file
GET    /api/v1/recorded/{meeting_id}        Retrieve full transcript JSON
GET    /api/v1/recorded/{meeting_id}/summary  Retrieve summary only
GET    /api/v1/recorded/                    List all recordings
DELETE /api/v1/recorded/{meeting_id}        Delete a recording
```

**Upload example:**
```bash
curl -X POST http://localhost:8000/api/v1/recorded/upload \
  -F "file=@interview.mp3"
```

---

## Data Structure

Transcripts are stored as JSON files in `data/transcripts/`:

```json
{
  "meeting_id": "meeting_001",
  "source_type": "uploaded_audio",
  "language": "en",
  "created_at": "2026-03-12T10:00:00Z",
  "duration_seconds": 1842.5,
  "segments": [
    {
      "speaker": "SPEAKER_00",
      "start": 0.82,
      "end": 4.91,
      "text": "Let's finalize the client onboarding flow this week."
    }
  ],
  "summary": {
    "overview": "Strong technical interview; candidate demonstrated depth in system design.",
    "strengths": ["Clear communication", "Relevant experience"],
    "concerns": ["Limited exposure to distributed systems"],
    "recommendation": "Hire",
    "action_items": ["Follow up on references"],
    "decisions": [],
    "topics": ["System design", "Past projects"]
  }
}
```

---

## Project Layout

```
sst/
├── main.py                   # FastAPI app entry point
├── config.yaml               # All configuration
├── requirements.txt
├── pipeline/
│   ├── audio_processor.py    # ffmpeg normalize → 16kHz mono WAV
│   ├── vad.py                # Silero VAD
│   ├── transcriber.py        # WhisperX ASR + word timestamps
│   ├── diarizer.py           # pyannote speaker diarization
│   ├── aligner.py            # merge speaker labels onto words
│   ├── cleaner.py            # filler removal, punctuation
│   └── summarizer.py         # Ollama LLM interview/candidate insights
├── models/
│   └── schemas.py            # Pydantic data models
├── storage/
│   └── transcript_store.py   # JSON transcript persistence
├── api/
│   └── recorded.py           # Upload + list + get transcript/summary
├── utils/
│   └── audio_utils.py        # audio helpers
└── data/
    ├── transcripts/          # stored transcript JSON files
    └── audio/                # temp uploads
```

---

## GPU Acceleration

To use CUDA, set in `config.yaml`:
```yaml
whisperx:
  device: cuda
  compute_type: float16
```

Install CUDA-enabled PyTorch:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```
