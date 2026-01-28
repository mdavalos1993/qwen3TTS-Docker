import base64
import io
import os
from typing import Any, Dict, List, Optional, Union

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from qwen_tts import Qwen3TTSModel


class TTSRequest(BaseModel):
    text: Union[str, List[str]] = Field(..., description="Text to synthesize.")
    language: Optional[Union[str, List[str]]] = Field(None, description="Spoken language.")
    speaker: Optional[Union[str, List[str]]] = Field(None, description="Speaker name.")
    instruct: Optional[Union[str, List[str]]] = Field(None, description="Style instruction.")
    ref_audio: Optional[Union[str, List[str]]] = Field(
        None, description="Reference audio (URL or base64)."
    )
    ref_text: Optional[Union[str, List[str]]] = Field(
        None, description="Transcription of reference audio."
    )
    mode: Optional[str] = Field(
        None, description="custom_voice | voice_design | voice_clone"
    )
    response_format: str = Field(
        "wav", description="wav | base64"
    )
    generation_kwargs: Optional[Dict[str, Any]] = Field(
        None, description="Extra kwargs forwarded to the generator."
    )


app = FastAPI(title="Qwen3-TTS API")

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-TTS-Base")
MODEL_MODE = os.getenv("MODEL_MODE", "voice_clone")
DEVICE_MAP = os.getenv("DEVICE_MAP", "cuda:0")
DTYPE = os.getenv("DTYPE", "float16")
ATTN_IMPL = os.getenv("ATTN_IMPL", "sdpa")

_model: Optional[Qwen3TTSModel] = None


def _torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(name.lower(), torch.float16)


def _normalize_language(
    value: Optional[Union[str, List[str]]]
) -> Optional[Union[str, List[str]]]:
    if value is None:
        return None
    if isinstance(value, list):
        return [_normalize_language(v) for v in value]  # type: ignore[misc]
    if not isinstance(value, str):
        return value
    lang = value.strip().lower()
    aliases = {
        "auto": "auto",
        "en": "english",
        "es": "spanish",
        "zh": "chinese",
        "ja": "japanese",
        "ko": "korean",
        "pt": "portuguese",
        "ru": "russian",
        "fr": "french",
        "de": "german",
        "it": "italian",
    }
    return aliases.get(lang, lang)


@app.on_event("startup")
def _load_model() -> None:
    global _model
    dtype = _torch_dtype(DTYPE)
    _model = Qwen3TTSModel.from_pretrained(
        MODEL_ID,
        device_map=DEVICE_MAP,
        torch_dtype=dtype,
        attn_implementation=ATTN_IMPL,
    )


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> Dict[str, str]:
    return {
        "model_id": MODEL_ID,
        "model_mode": MODEL_MODE,
        "device_map": DEVICE_MAP,
        "dtype": DTYPE,
        "attn_impl": ATTN_IMPL,
    }


@app.post("/tts")
def tts(req: TTSRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    mode = (req.mode or MODEL_MODE or "").lower()
    if mode not in {"custom_voice", "voice_design", "voice_clone"}:
        raise HTTPException(status_code=400, detail="Invalid mode.")

    if mode != MODEL_MODE:
        raise HTTPException(
            status_code=400,
            detail=f"Container is configured for mode '{MODEL_MODE}'.",
        )

    kwargs = req.generation_kwargs or {}
    language = _normalize_language(req.language)

    if mode == "custom_voice":
        wavs, sr = _model.generate_custom_voice(
            text=req.text,
            language=language,
            speaker=req.speaker,
            instruct=req.instruct,
            **kwargs,
        )
    elif mode == "voice_design":
        wavs, sr = _model.generate_voice_design(
            text=req.text,
            language=language,
            instruct=req.instruct,
            **kwargs,
        )
    else:
        wavs, sr = _model.generate_voice_clone(
            text=req.text,
            language=language,
            ref_audio=req.ref_audio,
            ref_text=req.ref_text,
            **kwargs,
        )

    if req.response_format.lower() == "base64" or isinstance(req.text, list):
        payload = []
        for wav in wavs:
            buf = io.BytesIO()
            sf.write(buf, wav, sr, format="WAV")
            payload.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        return JSONResponse({"sample_rate": sr, "audio_base64": payload})

    buf = io.BytesIO()
    sf.write(buf, wavs[0], sr, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")
