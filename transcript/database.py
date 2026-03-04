"""SQLite database for transcription history and full-text search."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from transcript import DatabaseError
from transcript.config import DATABASE_PATH
from transcript.transcriber import TranscriptionResult, TranscriptionSegment


def _get_connection(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path: Path = DATABASE_PATH) -> None:
    conn = _get_connection(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS transcriptions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT NOT NULL,
            language TEXT,
            language_probability REAL,
            model TEXT,
            task TEXT DEFAULT 'transcribe',
            duration REAL,
            full_text TEXT,
            segments_json TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            metadata_json TEXT
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS transcriptions_fts USING fts5(
            full_text,
            source_file,
            content='transcriptions',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS transcriptions_ai AFTER INSERT ON transcriptions BEGIN
            INSERT INTO transcriptions_fts(rowid, full_text, source_file)
            VALUES (new.id, new.full_text, new.source_file);
        END;

        CREATE TRIGGER IF NOT EXISTS transcriptions_ad AFTER DELETE ON transcriptions BEGIN
            INSERT INTO transcriptions_fts(transcriptions_fts, rowid, full_text, source_file)
            VALUES ('delete', old.id, old.full_text, old.source_file);
        END;
    """)
    conn.close()


def save_transcription(result: TranscriptionResult, metadata: Optional[dict] = None,
                       db_path: Path = DATABASE_PATH) -> int:
    init_db(db_path)
    conn = _get_connection(db_path)

    segments_data = [
        {
            "id": s.id, "start": s.start, "end": s.end, "text": s.text,
            "confidence": s.confidence, "no_speech_prob": s.no_speech_prob,
            "speaker": s.speaker,
        }
        for s in result.segments
    ]

    cursor = conn.execute(
        """INSERT INTO transcriptions
           (source_file, language, language_probability, model, task, duration,
            full_text, segments_json, metadata_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            str(result.source_file),
            result.language,
            result.language_probability,
            result.model_name,
            result.task,
            result.duration,
            result.text,
            json.dumps(segments_data, ensure_ascii=False),
            json.dumps(metadata or {}, ensure_ascii=False),
        ),
    )
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()
    return row_id


def search_transcriptions(query: str, limit: int = 20,
                          db_path: Path = DATABASE_PATH) -> list[dict]:
    init_db(db_path)
    conn = _get_connection(db_path)

    rows = conn.execute(
        """SELECT t.id, t.source_file, t.language, t.model, t.duration,
                  t.created_at, snippet(transcriptions_fts, 0, '**', '**', '...', 32) as snippet
           FROM transcriptions_fts
           JOIN transcriptions t ON t.id = transcriptions_fts.rowid
           WHERE transcriptions_fts MATCH ?
           ORDER BY rank
           LIMIT ?""",
        (query, limit),
    ).fetchall()
    conn.close()

    return [dict(r) for r in rows]


def search_with_timestamps(query: str, limit: int = 20,
                           db_path: Path = DATABASE_PATH) -> list[dict]:
    """Search and return matching segments with timestamps."""
    init_db(db_path)
    conn = _get_connection(db_path)

    rows = conn.execute(
        """SELECT t.id, t.source_file, t.language, t.model, t.duration,
                  t.created_at, t.segments_json
           FROM transcriptions_fts
           JOIN transcriptions t ON t.id = transcriptions_fts.rowid
           WHERE transcriptions_fts MATCH ?
           ORDER BY rank
           LIMIT ?""",
        (query, limit),
    ).fetchall()
    conn.close()

    results = []
    query_lower = query.lower()
    for row in rows:
        row_dict = dict(row)
        segments = json.loads(row_dict.pop("segments_json"))
        matching_segments = [
            s for s in segments if query_lower in s["text"].lower()
        ]
        row_dict["matching_segments"] = matching_segments
        results.append(row_dict)
    return results


def list_transcriptions(limit: int = 50, offset: int = 0,
                        db_path: Path = DATABASE_PATH) -> list[dict]:
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        """SELECT id, source_file, language, model, task, duration, created_at
           FROM transcriptions ORDER BY created_at DESC LIMIT ? OFFSET ?""",
        (limit, offset),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_transcription(transcription_id: int,
                      db_path: Path = DATABASE_PATH) -> Optional[dict]:
    init_db(db_path)
    conn = _get_connection(db_path)
    row = conn.execute(
        "SELECT * FROM transcriptions WHERE id = ?", (transcription_id,)
    ).fetchone()
    conn.close()
    if row is None:
        return None
    result = dict(row)
    result["segments"] = json.loads(result.pop("segments_json"))
    result["metadata"] = json.loads(result.pop("metadata_json"))
    return result


def delete_transcription(transcription_id: int,
                         db_path: Path = DATABASE_PATH) -> bool:
    init_db(db_path)
    conn = _get_connection(db_path)
    cursor = conn.execute(
        "DELETE FROM transcriptions WHERE id = ?", (transcription_id,)
    )
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def get_stats(db_path: Path = DATABASE_PATH) -> dict:
    init_db(db_path)
    conn = _get_connection(db_path)
    row = conn.execute(
        """SELECT COUNT(*) as total,
                  SUM(duration) as total_duration,
                  COUNT(DISTINCT language) as languages,
                  COUNT(DISTINCT model) as models
           FROM transcriptions"""
    ).fetchone()
    conn.close()
    return dict(row)
