import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

from faster_whisper import WhisperModel

from transcript import TranscriptionError
from transcript.audio import extract_audio, get_media_duration
from transcript.config import TranscriptionConfig
from transcript.utils import is_audio_file


@dataclass
class TranscriptionSegment:
    id: int
    start: float
    end: float
    text: str
    confidence: float = 0.0
    no_speech_prob: float = 0.0
    speaker: Optional[str] = None


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    segments: list[TranscriptionSegment]
    source_file: Path
    model_name: str
    duration: float
    task: str = "transcribe"


def resolve_device(device_preference: str) -> str:
    if device_preference != "auto":
        return device_preference
    return "auto"


def resolve_compute_type(compute_type: str, device: str) -> str:
    if compute_type != "auto":
        return compute_type
    if device == "cuda":
        return "float16"
    return "int8"


class Transcriber:
    def __init__(self, config: TranscriptionConfig):
        self.config = config
        self._model: Optional[WhisperModel] = None
        self._device: Optional[str] = None

    def load_model(self) -> None:
        self._device = resolve_device(self.config.device)
        compute_type = resolve_compute_type(self.config.compute_type, self._device)
        try:
            self._model = WhisperModel(
                self.config.model_name, device=self._device, compute_type=compute_type,
            )
        except Exception as e:
            try:
                self._model = WhisperModel(
                    self.config.model_name, device="cpu", compute_type="float32",
                )
                self._device = "cpu"
            except Exception:
                raise TranscriptionError(
                    f"Failed to load model '{self.config.model_name}': {e}"
                ) from e

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        if self._model is None:
            self.load_model()

        opts: dict = {
            "beam_size": self.config.beam_size,
            "best_of": self.config.best_of,
            "patience": self.config.patience,
            "temperature": list(self.config.temperature),
            "condition_on_previous_text": self.config.condition_on_previous_text,
            "no_speech_threshold": self.config.no_speech_threshold,
            "log_prob_threshold": self.config.log_prob_threshold,
            "compression_ratio_threshold": self.config.compression_ratio_threshold,
            "word_timestamps": self.config.word_timestamps,
            "vad_filter": self.config.vad_filter,
            "task": self.config.task,
        }

        if self.config.language:
            opts["language"] = self.config.language
        if self.config.initial_prompt:
            opts["initial_prompt"] = self.config.initial_prompt
        if self.config.hotwords:
            opts["hotwords"] = self.config.hotwords

        if self.config.vad_filter:
            opts["vad_parameters"] = {
                "min_silence_duration_ms": self.config.vad_min_silence_duration_ms,
                "speech_pad_ms": self.config.vad_speech_pad_ms,
                "min_speech_duration_ms": self.config.vad_min_speech_duration_ms,
                "max_speech_duration_s": self.config.vad_max_speech_duration_s,
            }

        try:
            segments_iter, info = self._model.transcribe(str(audio_path), **opts)

            segments = []
            full_text_parts = []
            for i, seg in enumerate(segments_iter):
                segments.append(
                    TranscriptionSegment(
                        id=i,
                        start=seg.start,
                        end=seg.end,
                        text=seg.text.strip(),
                        confidence=round(1.0 - abs(seg.avg_logprob), 2) if seg.avg_logprob else 0.0,
                        no_speech_prob=round(seg.no_speech_prob, 2) if seg.no_speech_prob else 0.0,
                    )
                )
                full_text_parts.append(seg.text.strip())
        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}") from e

        try:
            duration = get_media_duration(audio_path, self.config.ffmpeg_path)
        except Exception:
            duration = segments[-1].end if segments else 0.0

        return TranscriptionResult(
            text=" ".join(full_text_parts),
            language=info.language,
            language_probability=round(info.language_probability, 2),
            segments=segments,
            source_file=audio_path,
            model_name=self.config.model_name,
            duration=duration,
            task=self.config.task,
        )

    def transcribe_media(self, media_path: Path) -> TranscriptionResult:
        """Transcribe a video or audio file."""
        if is_audio_file(media_path):
            # Audio file: extract to WAV 16kHz mono
            audio_path = extract_audio(media_path, ffmpeg_path=self.config.ffmpeg_path)
        else:
            # Video file: extract audio track
            audio_path = extract_audio(media_path, ffmpeg_path=self.config.ffmpeg_path)

        try:
            result = self.transcribe(audio_path)
            result.source_file = media_path
            try:
                result.duration = get_media_duration(media_path, self.config.ffmpeg_path)
            except Exception:
                pass
            return result
        finally:
            audio_path.unlink(missing_ok=True)

    # Backward compatibility
    transcribe_video = transcribe_media

    def transcribe_batch(
        self,
        media_paths: list[Path],
        progress_callback: Optional[Callable[[int, int, Path], None]] = None,
    ) -> list[TranscriptionResult]:
        results = []
        total = len(media_paths)
        for i, path in enumerate(media_paths):
            if progress_callback:
                progress_callback(i, total, path)
            result = self.transcribe_media(path)
            results.append(result)
        if progress_callback:
            progress_callback(total, total, media_paths[-1])
        return results
