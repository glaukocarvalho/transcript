"""AI-powered summary and chapter detection using Ollama."""

import json
from typing import Optional

import httpx

from transcript import SummaryError
from transcript.config import OLLAMA_URL, OLLAMA_MODEL
from transcript.transcriber import TranscriptionResult
from transcript.utils import format_duration


def check_ollama_available(ollama_url: str = OLLAMA_URL) -> bool:
    try:
        r = httpx.get(f"{ollama_url}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_available_models(ollama_url: str = OLLAMA_URL) -> list[str]:
    try:
        r = httpx.get(f"{ollama_url}/api/tags", timeout=5)
        data = r.json()
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _call_ollama(prompt: str, model: str = OLLAMA_MODEL,
                 ollama_url: str = OLLAMA_URL) -> str:
    try:
        r = httpx.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json().get("response", "")
    except httpx.ConnectError:
        raise SummaryError(
            "Cannot connect to Ollama. Make sure it's running:\n"
            "  brew install ollama && ollama serve\n"
            f"  ollama pull {model}"
        )
    except Exception as e:
        raise SummaryError(f"Ollama request failed: {e}") from e


def generate_summary(result: TranscriptionResult, model: str = OLLAMA_MODEL,
                     ollama_url: str = OLLAMA_URL, language: str = "pt") -> dict:
    text = result.text[:8000]  # Limit to avoid token overflow

    prompt = f"""Analyze this transcription and provide a structured summary.
Respond in {language} language. Return ONLY valid JSON with this exact format:
{{
  "title": "suggested title for this content",
  "summary": "3-5 paragraph summary of the main content",
  "key_points": ["point 1", "point 2", "point 3", "point 4", "point 5"],
  "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
  "sentiment": "positive/negative/neutral/mixed"
}}

Transcription:
{text}"""

    response = _call_ollama(prompt, model, ollama_url)

    try:
        # Try to extract JSON from response
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
    except json.JSONDecodeError:
        pass

    # Fallback: return raw text
    return {
        "title": "Transcription Summary",
        "summary": response,
        "key_points": [],
        "keywords": [],
        "sentiment": "unknown",
    }


def detect_chapters(result: TranscriptionResult, model: str = OLLAMA_MODEL,
                    ollama_url: str = OLLAMA_URL,
                    language: str = "pt") -> list[dict]:
    # Build text with timestamps for context
    segments_text = []
    for seg in result.segments:
        ts = format_duration(seg.start)
        segments_text.append(f"[{ts}] {seg.text}")

    text = "\n".join(segments_text)[:8000]

    prompt = f"""Analyze this timestamped transcription and identify distinct topic changes / chapters.
Respond in {language} language. Return ONLY valid JSON array with this format:
[
  {{"timestamp": "MM:SS", "title": "Chapter title", "summary": "Brief description"}},
  ...
]
Identify between 3 and 10 chapters based on natural topic transitions.

Transcription:
{text}"""

    response = _call_ollama(prompt, model, ollama_url)

    try:
        start = response.find("[")
        end = response.rfind("]") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
    except json.JSONDecodeError:
        pass

    return [{"timestamp": "00:00", "title": "Full Content", "summary": "No chapters detected"}]
