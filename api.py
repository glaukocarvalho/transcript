"""FastAPI REST API for video transcription."""

import tempfile
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse

from transcript.config import TranscriptionConfig, WHISPER_MODELS, QUALITY_PRESETS
from transcript.transcriber import Transcriber
from transcript.exporters import export_result, save_result, ALL_FORMATS
from transcript.database import (
    save_transcription, search_transcriptions, search_with_timestamps,
    list_transcriptions, get_transcription, delete_transcription, get_stats,
)
from transcript.statistics import compute_statistics
from transcript.utils import generate_output_path

app = FastAPI(
    title="Video Transcription API",
    description="Transcribe video and audio files using faster-whisper",
    version="2.0.0",
)

# Cached transcribers per model
_transcribers: dict[str, Transcriber] = {}


def _get_transcriber(model: str = "small", device: str = "auto",
                     compute_type: str = "auto") -> Transcriber:
    key = f"{model}_{device}_{compute_type}"
    if key not in _transcribers:
        config = TranscriptionConfig(model_name=model, device=device, compute_type=compute_type)
        t = Transcriber(config)
        t.load_model()
        _transcribers[key] = t
    return _transcribers[key]


@app.get("/")
def root():
    return {"name": "Video Transcription API", "version": "2.0.0",
            "docs": "/docs", "models": WHISPER_MODELS}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("small"),
    language: Optional[str] = Form(None),
    task: str = Form("transcribe"),
    beam_size: int = Form(5),
    vad_filter: bool = Form(True),
    hotwords: Optional[str] = Form(None),
    initial_prompt: Optional[str] = Form(None),
    formats: str = Form("json"),
    preset: Optional[str] = Form(None),
):
    # Save uploaded file
    suffix = Path(file.filename or "video.mp4").suffix
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    content = await file.read()
    tmp.write(content)
    tmp.close()
    tmp_path = Path(tmp.name)

    try:
        if preset and preset in QUALITY_PRESETS:
            config = TranscriptionConfig.from_preset(preset, language=language, task=task)
        else:
            config = TranscriptionConfig(
                model_name=model, language=language, task=task,
                beam_size=beam_size, vad_filter=vad_filter,
                hotwords=hotwords, initial_prompt=initial_prompt,
            )

        transcriber = _get_transcriber(config.model_name, config.device, config.compute_type)
        transcriber.config = config

        result = transcriber.transcribe_media(tmp_path)
        result.source_file = Path(file.filename or "upload")

        # Save to database
        db_id = save_transcription(result)

        # Export requested formats
        exports = {}
        for fmt in formats.split(","):
            fmt = fmt.strip()
            if fmt in ALL_FORMATS:
                exported = export_result(result, fmt)
                if isinstance(exported, str):
                    exports[fmt] = exported

        # Statistics
        stats = compute_statistics(result)

        return {
            "id": db_id,
            "language": result.language,
            "language_probability": result.language_probability,
            "duration": result.duration,
            "model": result.model_name,
            "task": result.task,
            "text": result.text,
            "segments": [
                {"id": s.id, "start": s.start, "end": s.end, "text": s.text,
                 "confidence": s.confidence, "speaker": s.speaker}
                for s in result.segments
            ],
            "exports": exports,
            "statistics": stats["overview"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/transcriptions")
def api_list_transcriptions(limit: int = 50, offset: int = 0):
    return list_transcriptions(limit=limit, offset=offset)


@app.get("/transcriptions/{transcription_id}")
def api_get_transcription(transcription_id: int):
    result = get_transcription(transcription_id)
    if not result:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return result


@app.delete("/transcriptions/{transcription_id}")
def api_delete_transcription(transcription_id: int):
    if delete_transcription(transcription_id):
        return {"deleted": True}
    raise HTTPException(status_code=404, detail="Transcription not found")


@app.get("/search")
def api_search(q: str = Query(..., min_length=1), limit: int = 20, with_timestamps: bool = False):
    if with_timestamps:
        return search_with_timestamps(q, limit=limit)
    return search_transcriptions(q, limit=limit)


@app.get("/stats")
def api_stats():
    return get_stats()


@app.get("/models")
def api_models():
    return {"models": WHISPER_MODELS, "presets": QUALITY_PRESETS}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
