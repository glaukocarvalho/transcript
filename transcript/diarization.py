"""Speaker diarization - identify who is speaking when."""

from pathlib import Path
from typing import Optional

from transcript import DiarizationError
from transcript.transcriber import TranscriptionResult, TranscriptionSegment


def check_diarization_available() -> bool:
    try:
        from pyannote.audio import Pipeline
        return True
    except ImportError:
        return False


def diarize(
    audio_path: Path,
    result: TranscriptionResult,
    hf_token: Optional[str] = None,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> TranscriptionResult:
    if not check_diarization_available():
        raise DiarizationError(
            "pyannote.audio not installed. To enable speaker diarization:\n"
            "  pip install pyannote.audio torch torchaudio\n"
            "Then get a HuggingFace token at https://huggingface.co/settings/tokens\n"
            "and accept the model terms at https://huggingface.co/pyannote/speaker-diarization-3.1"
        )

    if not hf_token:
        raise DiarizationError(
            "HuggingFace token required for diarization.\n"
            "Get one at https://huggingface.co/settings/tokens\n"
            "Pass it with --hf-token or set HF_TOKEN environment variable."
        )

    try:
        from pyannote.audio import Pipeline
        import torch

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )

        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        pipeline.to(torch.device(device))

        diarization_params = {}
        if num_speakers is not None:
            diarization_params["num_speakers"] = num_speakers
        if min_speakers is not None:
            diarization_params["min_speakers"] = min_speakers
        if max_speakers is not None:
            diarization_params["max_speakers"] = max_speakers

        diarization_result = pipeline(str(audio_path), **diarization_params)

        # Build speaker timeline: list of (start, end, speaker_label)
        speaker_segments = []
        for turn, _, speaker in diarization_result.itertracks(yield_label=True):
            speaker_segments.append((turn.start, turn.end, speaker))

        # Assign speakers to transcription segments
        for seg in result.segments:
            seg_mid = (seg.start + seg.end) / 2
            best_speaker = None
            best_overlap = 0.0
            for sp_start, sp_end, sp_label in speaker_segments:
                overlap_start = max(seg.start, sp_start)
                overlap_end = min(seg.end, sp_end)
                overlap = max(0.0, overlap_end - overlap_start)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = sp_label
            seg.speaker = best_speaker or "Unknown"

        # Rename speakers to friendly names (Speaker 1, Speaker 2, ...)
        unique_speakers = []
        for seg in result.segments:
            if seg.speaker and seg.speaker not in unique_speakers and seg.speaker != "Unknown":
                unique_speakers.append(seg.speaker)

        speaker_map = {sp: f"Speaker {i+1}" for i, sp in enumerate(unique_speakers)}
        speaker_map["Unknown"] = "Unknown"

        for seg in result.segments:
            if seg.speaker:
                seg.speaker = speaker_map.get(seg.speaker, seg.speaker)

        return result

    except DiarizationError:
        raise
    except Exception as e:
        raise DiarizationError(f"Diarization failed: {e}") from e


def get_speaker_stats(result: TranscriptionResult) -> dict:
    speakers = {}
    for seg in result.segments:
        speaker = seg.speaker or "Unknown"
        if speaker not in speakers:
            speakers[speaker] = {"duration": 0.0, "segments": 0, "words": 0}
        speakers[speaker]["duration"] += seg.end - seg.start
        speakers[speaker]["segments"] += 1
        speakers[speaker]["words"] += len(seg.text.split())

    total_duration = sum(s["duration"] for s in speakers.values())
    for speaker in speakers.values():
        speaker["percentage"] = round(speaker["duration"] / total_duration * 100, 1) if total_duration > 0 else 0

    return speakers
