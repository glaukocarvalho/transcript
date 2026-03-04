from pathlib import Path
from typing import Optional

from transcript.config import SUPPORTED_MEDIA_EXTENSIONS, SUPPORTED_AUDIO_EXTENSIONS


def validate_media_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_MEDIA_EXTENSIONS))
        raise ValueError(
            f"Unsupported format '{path.suffix}'. Supported: {supported}"
        )


def is_audio_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def format_duration(seconds: float) -> str:
    hrs, remainder = divmod(int(seconds), 3600)
    mins, secs = divmod(remainder, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_timestamp(seconds: float, always_hours: bool = True,
                     decimal_marker: str = ".") -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    if always_hours or hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}{decimal_marker}{millis:03d}"
    return f"{mins:02d}:{secs:02d}{decimal_marker}{millis:03d}"


def generate_output_path(input_path: Path, fmt: str,
                         output_dir: Optional[Path] = None) -> Path:
    ext_map = {
        "txt": ".txt", "srt": ".srt", "json": ".json", "md": ".md",
        "vtt": ".vtt", "ass": ".ass", "csv": ".csv", "docx": ".docx", "pdf": ".pdf",
    }
    ext = ext_map.get(fmt, f".{fmt}")
    base_dir = output_dir or input_path.parent
    return base_dir / f"{input_path.stem}{ext}"


def seconds_to_ass_time(seconds: float) -> str:
    """Format seconds as H:MM:SS.cc (ASS format, centiseconds)."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int((seconds - int(seconds)) * 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"
