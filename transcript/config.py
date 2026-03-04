from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".webm", ".mov", ".flv", ".wmv", ".m4v",
}

SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".aac", ".ogg", ".wma", ".m4a", ".opus",
}

SUPPORTED_MEDIA_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_AUDIO_EXTENSIONS

SUPPORTED_EXPORT_FORMATS = {"txt", "srt", "json", "md", "vtt", "ass", "csv", "docx", "pdf"}

WHISPER_MODELS = [
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v1", "large-v2", "large-v3",
    "turbo",
    "distil-large-v3", "distil-medium.en", "distil-small.en",
]

LANGUAGE_CODES = {
    "Auto-detect": None,
    "English": "en",
    "Portuguese": "pt",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Japanese": "ja",
    "Chinese": "zh",
    "Korean": "ko",
    "Russian": "ru",
    "Dutch": "nl",
    "Arabic": "ar",
    "Hindi": "hi",
    "Turkish": "tr",
    "Polish": "pl",
    "Swedish": "sv",
    "Indonesian": "id",
    "Thai": "th",
    "Vietnamese": "vi",
    "Ukrainian": "uk",
}

QUALITY_PRESETS = {
    "fast": {
        "description": "Rápido, menor precisão",
        "model": "base",
        "beam_size": 1,
        "vad_filter": True,
        "condition_on_previous_text": False,
    },
    "balanced": {
        "description": "Equilíbrio entre velocidade e precisão",
        "model": "small",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": True,
    },
    "accurate": {
        "description": "Alta precisão, mais lento",
        "model": "medium",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": True,
    },
    "max": {
        "description": "Precisão máxima, significativamente mais lento",
        "model": "large-v3",
        "beam_size": 10,
        "vad_filter": True,
        "condition_on_previous_text": True,
    },
}

DATABASE_PATH = Path.home() / ".transcript" / "history.db"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"


@dataclass
class TranscriptionConfig:
    model_name: str = "small"
    language: Optional[str] = None
    task: str = "transcribe"  # "transcribe" or "translate" (to English)
    device: str = "auto"
    compute_type: str = "auto"
    word_timestamps: bool = False
    initial_prompt: Optional[str] = None
    hotwords: Optional[str] = None  # space-separated hot words
    output_formats: list[str] = field(default_factory=lambda: ["txt"])
    output_dir: Optional[Path] = None
    ffmpeg_path: str = "ffmpeg"

    # Precision parameters
    beam_size: int = 5
    best_of: int = 5
    patience: float = 1.0
    temperature: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    condition_on_previous_text: bool = True
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4

    # VAD
    vad_filter: bool = True
    vad_min_silence_duration_ms: int = 500
    vad_speech_pad_ms: int = 400
    vad_min_speech_duration_ms: int = 250
    vad_max_speech_duration_s: float = 0.0

    # Diarization
    diarize: bool = False
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    hf_token: Optional[str] = None

    # Summary
    generate_summary: bool = False
    detect_chapters: bool = False
    ollama_url: str = OLLAMA_URL
    ollama_model: str = OLLAMA_MODEL

    # Subtitle burn
    burn_subtitles: bool = False
    subtitle_font_size: int = 24
    subtitle_font_color: str = "white"
    subtitle_outline_color: str = "black"
    subtitle_position: str = "bottom"  # bottom, top, center

    # Database
    save_to_db: bool = True

    @classmethod
    def from_preset(cls, preset_name: str, **overrides) -> "TranscriptionConfig":
        if preset_name not in QUALITY_PRESETS:
            raise ValueError(
                f"Unknown preset: {preset_name}. "
                f"Available: {list(QUALITY_PRESETS.keys())}"
            )
        preset = QUALITY_PRESETS[preset_name]
        config = cls(
            model_name=preset["model"],
            beam_size=preset["beam_size"],
            vad_filter=preset["vad_filter"],
            condition_on_previous_text=preset["condition_on_previous_text"],
        )
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config
