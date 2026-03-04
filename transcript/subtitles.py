"""Burn subtitles into video using ffmpeg."""

import tempfile
from pathlib import Path
from typing import Optional

import ffmpeg

from transcript import TranscriptError
from transcript.transcriber import TranscriptionResult
from transcript.exporters import export_srt


def burn_subtitles(
    video_path: Path,
    result: TranscriptionResult,
    output_path: Optional[Path] = None,
    font_size: int = 24,
    font_color: str = "white",
    outline_color: str = "black",
    position: str = "bottom",
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    if output_path is None:
        output_path = video_path.parent / f"{video_path.stem}_subtitled{video_path.suffix}"

    # Write SRT to temp file
    srt_content = export_srt(result)
    srt_tmp = tempfile.NamedTemporaryFile(suffix=".srt", mode="w",
                                          delete=False, encoding="utf-8")
    srt_tmp.write(srt_content)
    srt_tmp.close()
    srt_path = srt_tmp.name

    # Map position to ffmpeg alignment
    alignment_map = {
        "bottom": 2,
        "top": 6,
        "center": 10,
    }
    alignment = alignment_map.get(position, 2)
    margin_v = 30

    # Build subtitle filter
    style = (
        f"FontSize={font_size},"
        f"PrimaryColour=&H00FFFFFF,"
        f"OutlineColour=&H00000000,"
        f"Outline=2,"
        f"Shadow=1,"
        f"Alignment={alignment},"
        f"MarginV={margin_v}"
    )
    subtitle_filter = f"subtitles={srt_path}:force_style='{style}'"

    try:
        (
            ffmpeg
            .input(str(video_path))
            .output(str(output_path), vf=subtitle_filter, acodec="copy")
            .overwrite_output()
            .run(cmd=ffmpeg_path, capture_stderr=True, quiet=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode("utf-8", errors="replace") if e.stderr else "Unknown"
        raise TranscriptError(f"Failed to burn subtitles: {stderr}") from e
    finally:
        Path(srt_path).unlink(missing_ok=True)

    return output_path
