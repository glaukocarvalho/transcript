"""Audio and text statistics from transcription results."""

import re
from collections import Counter
from typing import Optional

from transcript.transcriber import TranscriptionResult
from transcript.utils import format_duration


def compute_statistics(result: TranscriptionResult) -> dict:
    segments = result.segments
    if not segments:
        return {"error": "No segments to analyze"}

    # Basic counts
    all_text = result.text
    words = all_text.split()
    total_words = len(words)
    total_chars = len(all_text)
    total_segments = len(segments)

    # Duration analysis
    total_duration = result.duration
    speech_duration = sum(seg.end - seg.start for seg in segments)
    silence_duration = max(0, total_duration - speech_duration)

    # Words per minute
    wpm = (total_words / speech_duration * 60) if speech_duration > 0 else 0

    # Confidence analysis
    confidences = [seg.confidence for seg in segments if seg.confidence > 0]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
    low_confidence_segments = [
        {
            "id": seg.id,
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
            "confidence": seg.confidence,
            "start_formatted": format_duration(seg.start),
        }
        for seg in segments if seg.confidence < 0.5
    ]

    # Word frequency (filter stopwords roughly)
    stopwords = {
        "a", "o", "e", "de", "do", "da", "em", "que", "um", "uma", "os", "as",
        "para", "com", "no", "na", "se", "por", "mais", "mas", "como", "dos",
        "das", "the", "is", "are", "was", "were", "be", "been", "being", "have",
        "has", "had", "do", "does", "did", "will", "would", "could", "should",
        "may", "might", "can", "shall", "a", "an", "the", "and", "but", "or",
        "so", "if", "of", "at", "by", "for", "with", "to", "in", "on", "it",
        "is", "not", "this", "that", "i", "you", "he", "she", "we", "they",
        "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
    }
    clean_words = [
        w.lower().strip(".,!?;:\"'()[]{}") for w in words
        if len(w) > 2 and w.lower().strip(".,!?;:\"'()[]{}") not in stopwords
    ]
    word_freq = Counter(clean_words).most_common(30)

    # Segment duration stats
    seg_durations = [seg.end - seg.start for seg in segments]
    avg_seg_duration = sum(seg_durations) / len(seg_durations)
    min_seg_duration = min(seg_durations)
    max_seg_duration = max(seg_durations)

    # Speaker stats (if diarization was done)
    speaker_stats = {}
    if any(seg.speaker for seg in segments):
        for seg in segments:
            sp = seg.speaker or "Unknown"
            if sp not in speaker_stats:
                speaker_stats[sp] = {"duration": 0, "segments": 0, "words": 0}
            speaker_stats[sp]["duration"] += seg.end - seg.start
            speaker_stats[sp]["segments"] += 1
            speaker_stats[sp]["words"] += len(seg.text.split())

        total_sp_dur = sum(s["duration"] for s in speaker_stats.values())
        for sp in speaker_stats.values():
            sp["percentage"] = round(sp["duration"] / total_sp_dur * 100, 1) if total_sp_dur > 0 else 0
            sp["duration_formatted"] = format_duration(sp["duration"])

    return {
        "overview": {
            "total_duration": total_duration,
            "total_duration_formatted": format_duration(total_duration),
            "speech_duration": round(speech_duration, 1),
            "speech_duration_formatted": format_duration(speech_duration),
            "silence_duration": round(silence_duration, 1),
            "silence_percentage": round(silence_duration / total_duration * 100, 1) if total_duration > 0 else 0,
            "total_words": total_words,
            "total_characters": total_chars,
            "total_segments": total_segments,
            "words_per_minute": round(wpm, 1),
        },
        "confidence": {
            "average": round(avg_confidence, 2),
            "low_confidence_count": len(low_confidence_segments),
            "low_confidence_segments": low_confidence_segments[:10],
        },
        "segments": {
            "average_duration": round(avg_seg_duration, 2),
            "min_duration": round(min_seg_duration, 2),
            "max_duration": round(max_seg_duration, 2),
        },
        "word_frequency": word_freq,
        "speaker_stats": speaker_stats,
    }
