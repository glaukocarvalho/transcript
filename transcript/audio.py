import tempfile
from pathlib import Path
from typing import Optional

import ffmpeg

from transcript import AudioExtractionError
from transcript.config import SUPPORTED_MEDIA_EXTENSIONS, SUPPORTED_AUDIO_EXTENSIONS


def extract_audio(media_path: Path, output_path: Optional[Path] = None,
                  ffmpeg_path: str = "ffmpeg") -> Path:
    if not media_path.exists():
        raise FileNotFoundError(f"File not found: {media_path}")

    if media_path.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_MEDIA_EXTENSIONS))
        raise AudioExtractionError(
            f"Unsupported format '{media_path.suffix}'. Supported: {supported}"
        )

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        output_path = Path(tmp.name)

    try:
        (
            ffmpeg
            .input(str(media_path))
            .output(str(output_path), ac=1, ar=16000, format="wav")
            .overwrite_output()
            .run(cmd=ffmpeg_path, capture_stderr=True, quiet=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode("utf-8", errors="replace") if e.stderr else "Unknown error"
        raise AudioExtractionError(
            f"Failed to extract audio from '{media_path.name}': {stderr}"
        ) from e

    return output_path


def get_media_duration(media_path: Path, ffmpeg_path: str = "ffmpeg") -> float:
    try:
        ffprobe_path = ffmpeg_path.replace("ffmpeg", "ffprobe") if "ffmpeg" in ffmpeg_path else "ffprobe"
        probe = ffmpeg.probe(str(media_path), cmd=ffprobe_path)
        return float(probe["format"]["duration"])
    except (ffmpeg.Error, KeyError, ValueError) as e:
        raise AudioExtractionError(
            f"Failed to get duration for '{media_path.name}': {e}"
        ) from e


# Keep old name for backward compatibility
get_video_duration = get_media_duration
