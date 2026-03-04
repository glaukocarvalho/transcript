"""Transcript - Complete video transcription toolkit."""

__version__ = "2.0.0"


class TranscriptError(Exception):
    """Base exception for the transcript package."""


class AudioExtractionError(TranscriptError):
    """Failed to extract audio from video."""


class TranscriptionError(TranscriptError):
    """Failed to transcribe audio."""


class ExportError(TranscriptError):
    """Failed to export transcription result."""


class YouTubeError(TranscriptError):
    """Failed to download from YouTube."""


class DiarizationError(TranscriptError):
    """Failed to perform speaker diarization."""


class DatabaseError(TranscriptError):
    """Database operation failed."""


class SummaryError(TranscriptError):
    """Failed to generate summary."""
