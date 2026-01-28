# Qwen3-TTS Docker API

Minimal API server for Qwen3-TTS using FastAPI + NVIDIA GPU.

## Features
- One-command Docker Compose startup.
- Single-model, single-mode container (custom_voice, voice_design, voice_clone).
- WAV streaming or base64 JSON responses.

## Requirements
- Docker + Docker Compose
- NVIDIA Container Toolkit installed on the host

## Quick start
1) Copy `.env.example` to `.env` and set:
   - `MODEL_ID`
   - `MODEL_MODE` (custom_voice | voice_design | voice_clone)
2) (Optional) Set `HUGGINGFACE_HUB_TOKEN` if the model is gated.
3) Build and run:
```bash
docker compose up --build
```

API will be available at `http://localhost:8000`.

## Endpoints
- `GET /health`
- `GET /info`
- `POST /tts`

## Request schema (POST /tts)
```json
{
  "text": "string | string[]",
  "language": "string | string[]",
  "speaker": "string | string[]",
  "instruct": "string | string[]",
  "ref_audio": "string | string[]",
  "ref_text": "string | string[]",
  "mode": "custom_voice | voice_design | voice_clone",
  "response_format": "wav | base64",
  "generation_kwargs": {}
}
```

Notes:
- `language` supports: auto, chinese, english, french, german, italian, japanese, korean, portuguese, russian, spanish.
- Use lists for batch inference.
- If `response_format` is `base64`, the response is JSON with `audio_base64[]`.

## Examples

### Custom Voice (Spanish)
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hola desde Qwen3 TTS.",
    "language": "spanish",
    "speaker": "Ryan",
    "instruct": "Cheerful.",
    "mode": "custom_voice"
  }' --output out.wav
```

### Voice Design
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello! This is Qwen3 TTS.",
    "language": "english",
    "instruct": "A soft and warm female voice.",
    "mode": "voice_design"
  }' --output out.wav
```

### Voice Clone
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello! This is Qwen3 TTS.",
    "language": "english",
    "ref_audio": "https://example.com/sample.wav",
    "ref_text": "Hello, this is a sample.",
    "mode": "voice_clone"
  }' --output out.wav
```

## Model selection
Set `MODEL_ID` to a Qwen3-TTS model on Hugging Face, for example:
```text
Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

## Environment variables
```text
MODEL_ID=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
MODEL_MODE=custom_voice
DEVICE_MAP=cuda:0
DTYPE=float16
ATTN_IMPL=sdpa
HUGGINGFACE_HUB_TOKEN=
```

## Notes
- The container is locked to a single `MODEL_MODE`. Use multiple services if you need more than one mode.
- If you need a UI, use ComfyUI with its Qwen3-TTS plugin instead of this API.
