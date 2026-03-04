"""YouTube video/audio download using yt-dlp."""

import tempfile
from pathlib import Path
from typing import Optional

from transcript import YouTubeError


def download_audio(url: str, output_dir: Optional[Path] = None,
                   ffmpeg_path: str = "ffmpeg") -> tuple[Path, dict]:
    try:
        import yt_dlp
    except ImportError:
        raise YouTubeError("yt-dlp not installed. Run: pip install yt-dlp")

    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="transcript_yt_"))
    output_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
        "ffmpeg_location": ffmpeg_path if ffmpeg_path != "ffmpeg" else None,
        "quiet": True,
        "no_warnings": True,
    }
    # Remove None values
    ydl_opts = {k: v for k, v in ydl_opts.items() if v is not None}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            metadata = {
                "title": info.get("title", "Unknown"),
                "channel": info.get("channel", info.get("uploader", "Unknown")),
                "duration": info.get("duration", 0),
                "url": url,
                "description": info.get("description", ""),
                "upload_date": info.get("upload_date", ""),
                "view_count": info.get("view_count", 0),
            }

            # Find the downloaded WAV file
            wav_files = list(output_dir.glob("*.wav"))
            if not wav_files:
                # Fallback: look for any audio file
                audio_files = list(output_dir.glob("*.*"))
                if audio_files:
                    return audio_files[0], metadata
                raise YouTubeError("No audio file found after download")

            return wav_files[0], metadata

    except yt_dlp.utils.DownloadError as e:
        raise YouTubeError(f"Failed to download: {e}") from e
    except Exception as e:
        raise YouTubeError(f"YouTube download error: {e}") from e


def get_video_info(url: str) -> dict:
    try:
        import yt_dlp
    except ImportError:
        raise YouTubeError("yt-dlp not installed. Run: pip install yt-dlp")

    ydl_opts = {"quiet": True, "no_warnings": True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "title": info.get("title", "Unknown"),
                "channel": info.get("channel", info.get("uploader", "Unknown")),
                "duration": info.get("duration", 0),
                "url": url,
                "thumbnail": info.get("thumbnail", ""),
            }
    except Exception as e:
        raise YouTubeError(f"Failed to get video info: {e}") from e


def get_playlist_urls(playlist_url: str) -> list[dict]:
    try:
        import yt_dlp
    except ImportError:
        raise YouTubeError("yt-dlp not installed. Run: pip install yt-dlp")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlistend": 500,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(playlist_url, download=False)
            entries = info.get("entries", [])
            return [
                {
                    "url": entry.get("url", entry.get("webpage_url", "")),
                    "title": entry.get("title", "Unknown"),
                    "duration": entry.get("duration", 0),
                }
                for entry in entries if entry
            ]
    except Exception as e:
        raise YouTubeError(f"Failed to get playlist: {e}") from e
