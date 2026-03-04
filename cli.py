#!/usr/bin/env python3
"""Complete video transcription CLI with all features."""

import argparse
import os
import sys
import time
from pathlib import Path

from transcript.config import (
    TranscriptionConfig,
    WHISPER_MODELS,
    SUPPORTED_EXPORT_FORMATS,
    QUALITY_PRESETS,
)
from transcript.exporters import save_result, ALL_FORMATS
from transcript.transcriber import Transcriber
from transcript.utils import validate_media_file, format_duration, generate_output_path
from transcript.database import save_transcription
from transcript.statistics import compute_statistics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe video/audio files using faster-whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  (default)    Transcribe files
  search       Search transcription history
  history      List past transcriptions
  stats        Show database statistics
  youtube      Download and transcribe YouTube video
  watch        Monitor folder for new files
  realtime     Real-time microphone transcription
  api          Start REST API server

Examples:
  python cli.py video.mp4
  python cli.py video.mp4 --preset accurate --formats txt srt
  python cli.py audio.mp3 --model medium --language pt
  python cli.py video.mp4 --translate --formats txt
  python cli.py video.mp4 --hotwords "Python Django FastAPI"
  python cli.py video.mp4 --summary --chapters
  python cli.py video.mp4 --burn-subtitles
  python cli.py search "machine learning"
  python cli.py youtube "https://youtube.com/watch?v=..."
  python cli.py watch ./videos --formats srt txt
  python cli.py realtime
  python cli.py api --port 8000
        """,
    )
    sub = parser.add_subparsers(dest="command")

    # ── SEARCH ─────────────────────────
    p_search = sub.add_parser("search", help="Search transcription history")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--timestamps", action="store_true", help="Show matching timestamps")
    p_search.add_argument("--limit", type=int, default=10)

    # ── HISTORY ────────────────────────
    p_history = sub.add_parser("history", help="List past transcriptions")
    p_history.add_argument("--limit", type=int, default=20)

    # ── STATS ──────────────────────────
    sub.add_parser("stats", help="Show database statistics")

    # ── YOUTUBE ────────────────────────
    p_yt = sub.add_parser("youtube", help="Transcribe YouTube video")
    p_yt.add_argument("url", help="YouTube URL")
    p_yt.add_argument("-m", "--model", default="small", choices=WHISPER_MODELS)
    p_yt.add_argument("-p", "--preset", choices=list(QUALITY_PRESETS.keys()))
    p_yt.add_argument("-l", "--language", default=None)
    p_yt.add_argument("-f", "--formats", nargs="+", default=["txt"], choices=sorted(ALL_FORMATS))
    p_yt.add_argument("-o", "--output-dir", type=Path, default=Path("."))
    p_yt.add_argument("--translate", action="store_true")

    # ── WATCH ──────────────────────────
    p_watch = sub.add_parser("watch", help="Monitor folder for new files")
    p_watch.add_argument("folder", type=Path, help="Folder to watch")
    p_watch.add_argument("-m", "--model", default="small", choices=WHISPER_MODELS)
    p_watch.add_argument("-f", "--formats", nargs="+", default=["txt"], choices=sorted(ALL_FORMATS))
    p_watch.add_argument("-o", "--output-dir", type=Path, default=None)

    # ── REALTIME ───────────────────────
    p_rt = sub.add_parser("realtime", help="Real-time mic transcription")
    p_rt.add_argument("-m", "--model", default="base", choices=WHISPER_MODELS)
    p_rt.add_argument("-l", "--language", default=None)

    # ── API ────────────────────────────
    p_api = sub.add_parser("api", help="Start REST API server")
    p_api.add_argument("--host", default="0.0.0.0")
    p_api.add_argument("--port", type=int, default=8000)

    # ── Main transcription args (when no subcommand) ──
    parser.add_argument("files", nargs="*", type=Path, help="Media file(s) to transcribe")

    # Quality
    quality = parser.add_argument_group("quality")
    quality.add_argument("--preset", "-p", choices=list(QUALITY_PRESETS.keys()))
    quality.add_argument("-m", "--model", default="small", choices=WHISPER_MODELS)
    quality.add_argument("--beam-size", type=int, default=5)
    quality.add_argument("--best-of", type=int, default=5)
    quality.add_argument("--patience", type=float, default=1.0)

    # Language & context
    lang = parser.add_argument_group("language")
    lang.add_argument("-l", "--language", default=None)
    lang.add_argument("--translate", action="store_true", help="Translate to English")
    lang.add_argument("--initial-prompt", default=None)
    lang.add_argument("--hotwords", default=None, help="Space-separated hot words")
    lang.add_argument("--no-condition-previous", action="store_true")

    # VAD
    vad = parser.add_argument_group("vad")
    vad.add_argument("--no-vad", action="store_true")
    vad.add_argument("--vad-min-silence", type=int, default=500)
    vad.add_argument("--vad-speech-pad", type=int, default=400)

    # Thresholds
    thresh = parser.add_argument_group("thresholds")
    thresh.add_argument("--no-speech-threshold", type=float, default=0.6)
    thresh.add_argument("--compression-ratio-threshold", type=float, default=2.4)

    # Output
    output = parser.add_argument_group("output")
    output.add_argument("-f", "--formats", nargs="+", default=["txt"], choices=sorted(ALL_FORMATS))
    output.add_argument("-o", "--output-dir", type=Path, default=None)
    output.add_argument("--word-timestamps", action="store_true")
    output.add_argument("--no-save-db", action="store_true", help="Don't save to history")

    # Features
    features = parser.add_argument_group("features")
    features.add_argument("--summary", action="store_true", help="Generate AI summary (requires Ollama)")
    features.add_argument("--chapters", action="store_true", help="Detect chapters (requires Ollama)")
    features.add_argument("--statistics", action="store_true", help="Show transcription statistics")
    features.add_argument("--burn-subtitles", action="store_true", help="Burn subtitles into video")
    features.add_argument("--diarize", action="store_true", help="Identify speakers")
    features.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="HuggingFace token for diarization")
    features.add_argument("--num-speakers", type=int, default=None)

    # Device
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--compute-type", default="auto", choices=["auto", "int8", "float16", "float32"])

    return parser


def cmd_search(args):
    from transcript.database import search_transcriptions, search_with_timestamps
    if args.timestamps:
        results = search_with_timestamps(args.query, limit=args.limit)
        for r in results:
            print(f"\n📄 {r['source_file']} ({r['language']}, {r['created_at']})")
            for seg in r.get("matching_segments", []):
                print(f"  [{format_duration(seg['start'])}] {seg['text']}")
    else:
        results = search_transcriptions(args.query, limit=args.limit)
        for r in results:
            print(f"\n📄 {r['source_file']} ({r['language']}, {format_duration(r['duration'])})")
            print(f"   {r['snippet']}")
    if not results:
        print("No results found.")
    return 0


def cmd_history(args):
    from transcript.database import list_transcriptions
    results = list_transcriptions(limit=args.limit)
    if not results:
        print("No transcriptions yet.")
        return 0
    for r in results:
        dur = format_duration(r['duration']) if r['duration'] else "?"
        print(f"  [{r['id']}] {r['source_file']} | {r['language']} | {r['model']} | {dur} | {r['created_at']}")
    return 0


def cmd_stats(args):
    from transcript.database import get_stats
    s = get_stats()
    print(f"Total transcriptions: {s['total']}")
    print(f"Total duration: {format_duration(s['total_duration'] or 0)}")
    print(f"Languages: {s['languages']}")
    print(f"Models used: {s['models']}")
    return 0


def cmd_youtube(args):
    from transcript.youtube import download_audio
    print(f"Downloading audio from YouTube...")
    audio_path, metadata = download_audio(args.url, args.output_dir)
    print(f"  Title: {metadata['title']}")
    print(f"  Channel: {metadata['channel']}")

    task = "translate" if args.translate else "transcribe"
    if args.preset:
        config = TranscriptionConfig.from_preset(args.preset, language=args.language, task=task)
    else:
        config = TranscriptionConfig(model_name=args.model, language=args.language, task=task)

    config.output_formats = args.formats
    config.output_dir = args.output_dir

    print(f"Loading model '{config.model_name}'...")
    transcriber = Transcriber(config)
    transcriber.load_model()

    print(f"Transcribing...")
    result = transcriber.transcribe_media(audio_path)
    result.source_file = Path(metadata["title"])

    print(f"  Language: {result.language} ({result.language_probability:.0%})")
    print(f"  Duration: {format_duration(result.duration)}")

    for fmt in config.output_formats:
        out = generate_output_path(Path(metadata["title"].replace("/", "_")), fmt, args.output_dir)
        save_result(result, fmt, out)
        print(f"  Saved: {out}")

    save_transcription(result, metadata=metadata)
    audio_path.unlink(missing_ok=True)
    return 0


def cmd_watch(args):
    from transcript.watcher import FolderWatcher

    config = TranscriptionConfig(model_name=args.model, output_formats=args.formats)

    def on_found(path):
        print(f"  New file: {path.name}")

    def on_done(path, outputs):
        print(f"  Done: {path.name} → {', '.join(str(o) for o in outputs)}")

    def on_error(path, e):
        print(f"  Error: {path.name}: {e}")

    watcher = FolderWatcher(
        args.folder, config, output_dir=args.output_dir,
        on_file_found=on_found, on_file_done=on_done, on_error=on_error,
    )

    print(f"Watching {args.folder} for new media files... (Ctrl+C to stop)")
    watcher.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
        print("\nStopped.")
    return 0


def cmd_realtime(args):
    from transcript.realtime import RealtimeTranscriber

    config = TranscriptionConfig(model_name=args.model, language=args.language)

    def on_text(text, elapsed):
        print(f"  > {text}")

    rt = RealtimeTranscriber(config, on_text=on_text)
    print(f"Real-time transcription (model: {args.model}). Speak into your mic... Ctrl+C to stop.")
    rt.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        full_text = rt.stop()
        print(f"\n--- Full transcript ---\n{full_text}")
    return 0


def cmd_api(args):
    import uvicorn
    print(f"Starting API server on {args.host}:{args.port}...")
    print(f"Docs: http://localhost:{args.port}/docs")
    uvicorn.run("api:app", host=args.host, port=args.port, reload=False)
    return 0


def cmd_transcribe(args):
    if not args.files:
        print("Error: No files specified. Use --help for usage.", file=sys.stderr)
        return 1

    task = "translate" if args.translate else "transcribe"

    if args.preset:
        config = TranscriptionConfig.from_preset(
            args.preset, language=args.language, device=args.device,
            compute_type=args.compute_type, task=task,
            word_timestamps=args.word_timestamps, initial_prompt=args.initial_prompt,
            hotwords=args.hotwords, output_formats=args.formats, output_dir=args.output_dir,
        )
        print(f"Preset: {args.preset} ({QUALITY_PRESETS[args.preset]['description']})")
    else:
        config = TranscriptionConfig(
            model_name=args.model, language=args.language, device=args.device,
            compute_type=args.compute_type, task=task,
            beam_size=args.beam_size, best_of=args.best_of, patience=args.patience,
            condition_on_previous_text=not args.no_condition_previous,
            word_timestamps=args.word_timestamps, initial_prompt=args.initial_prompt,
            hotwords=args.hotwords, output_formats=args.formats, output_dir=args.output_dir,
            vad_filter=not args.no_vad, vad_min_silence_duration_ms=args.vad_min_silence,
            vad_speech_pad_ms=args.vad_speech_pad,
            no_speech_threshold=args.no_speech_threshold,
            compression_ratio_threshold=args.compression_ratio_threshold,
        )

    for f in args.files:
        try:
            validate_media_file(f)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model '{config.model_name}'...")
    transcriber = Transcriber(config)
    try:
        transcriber.load_model()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Model loaded (device: {transcriber._device})")
    print(f"Settings: beam={config.beam_size}, VAD={'on' if config.vad_filter else 'off'}, "
          f"task={config.task}" + (f", hotwords='{config.hotwords}'" if config.hotwords else ""))
    print()

    total = len(args.files)
    start_time = time.time()

    for i, file_path in enumerate(args.files, start=1):
        file_start = time.time()
        prefix = f"[{i}/{total}] " if total > 1 else ""
        print(f"{prefix}Processing: {file_path.name}")

        try:
            result = transcriber.transcribe_media(file_path)
        except Exception as e:
            print(f"  Error: {e}", file=sys.stderr)
            continue

        print(f"  Language: {result.language} ({result.language_probability:.0%})")
        print(f"  Duration: {format_duration(result.duration)}")
        print(f"  Segments: {len(result.segments)}")

        # Diarization
        if args.diarize:
            try:
                from transcript.diarization import diarize
                from transcript.audio import extract_audio
                print(f"  Identifying speakers...")
                audio_path = extract_audio(file_path)
                result = diarize(audio_path, result, hf_token=args.hf_token,
                                 num_speakers=args.num_speakers)
                audio_path.unlink(missing_ok=True)
                speakers = set(s.speaker for s in result.segments if s.speaker)
                print(f"  Speakers found: {len(speakers)}")
            except Exception as e:
                print(f"  Diarization error: {e}", file=sys.stderr)

        # Export
        for fmt in config.output_formats:
            out = generate_output_path(file_path, fmt, config.output_dir)
            save_result(result, fmt, out)
            print(f"  Saved: {out}")

        # Save to DB
        if not args.no_save_db:
            db_id = save_transcription(result)
            print(f"  Database ID: {db_id}")

        # Burn subtitles
        if args.burn_subtitles and file_path.suffix.lower() not in {".mp3", ".wav", ".flac", ".aac", ".ogg", ".wma", ".m4a", ".opus"}:
            try:
                from transcript.subtitles import burn_subtitles
                print(f"  Burning subtitles...")
                sub_path = burn_subtitles(file_path, result)
                print(f"  Subtitled: {sub_path}")
            except Exception as e:
                print(f"  Subtitle error: {e}", file=sys.stderr)

        # Statistics
        if args.statistics:
            stats = compute_statistics(result)
            ov = stats["overview"]
            print(f"  Stats: {ov['total_words']} words, {ov['words_per_minute']} WPM, "
                  f"{ov['silence_percentage']}% silence")
            conf = stats["confidence"]
            print(f"  Confidence: avg={conf['average']}, low_segments={conf['low_confidence_count']}")

        # Summary
        if args.summary:
            try:
                from transcript.summary import generate_summary
                print(f"  Generating summary...")
                summary = generate_summary(result, language=result.language)
                print(f"  Title: {summary.get('title', 'N/A')}")
                print(f"  Summary: {summary.get('summary', 'N/A')[:200]}...")
                if summary.get("key_points"):
                    for kp in summary["key_points"][:5]:
                        print(f"    • {kp}")
            except Exception as e:
                print(f"  Summary error: {e}", file=sys.stderr)

        # Chapters
        if args.chapters:
            try:
                from transcript.summary import detect_chapters
                print(f"  Detecting chapters...")
                chapters = detect_chapters(result, language=result.language)
                for ch in chapters:
                    print(f"    [{ch.get('timestamp', '?')}] {ch.get('title', '?')}")
            except Exception as e:
                print(f"  Chapters error: {e}", file=sys.stderr)

        elapsed = time.time() - file_start
        print(f"  Done in {elapsed:.1f}s\n")

    total_elapsed = time.time() - start_time
    print(f"Completed {total} file(s) in {total_elapsed:.1f}s")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    commands = {
        "search": cmd_search,
        "history": cmd_history,
        "stats": cmd_stats,
        "youtube": cmd_youtube,
        "watch": cmd_watch,
        "realtime": cmd_realtime,
        "api": cmd_api,
    }

    if args.command in commands:
        return commands[args.command](args)
    return cmd_transcribe(args)


if __name__ == "__main__":
    sys.exit(main())
