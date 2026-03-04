"""Streamlit web interface — full-featured video transcription toolkit."""

import tempfile
from pathlib import Path

import streamlit as st

from transcript.config import (
    TranscriptionConfig,
    WHISPER_MODELS,
    SUPPORTED_EXPORT_FORMATS,
    LANGUAGE_CODES,
    QUALITY_PRESETS,
)
from transcript.exporters import export_result, ALL_FORMATS
from transcript.transcriber import Transcriber, TranscriptionResult
from transcript.utils import format_duration
from transcript.database import save_transcription, list_transcriptions, search_with_timestamps, get_stats
from transcript.statistics import compute_statistics

st.set_page_config(page_title="Video Transcription", page_icon="\U0001f3a4", layout="wide")


@st.cache_resource
def get_transcriber(model_name: str, device: str, compute_type: str) -> Transcriber:
    config = TranscriptionConfig(model_name=model_name, device=device, compute_type=compute_type)
    t = Transcriber(config)
    t.load_model()
    return t


def save_uploaded_file(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(uploaded_file.getvalue())
    tmp.close()
    return Path(tmp.name)


def display_results(result: TranscriptionResult, export_formats: list[str], filename: str):
    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Language", f"{result.language} ({result.language_probability:.0%})")
    c2.metric("Duration", format_duration(result.duration))
    c3.metric("Segments", len(result.segments))
    c4.metric("Task", result.task.capitalize())

    # Editable transcript
    with st.expander("\U0001f4dd Transcript", expanded=True):
        edited_text = st.text_area("Edit transcript", value=result.text, height=300,
                                   label_visibility="collapsed")

    # Segments with confidence colors
    with st.expander("\U0001f4ca Segments"):
        seg_data = []
        for seg in result.segments:
            conf_emoji = "\U0001f7e2" if seg.confidence >= 0.7 else ("\U0001f7e1" if seg.confidence >= 0.4 else "\U0001f534")
            row = {
                "": conf_emoji,
                "Start": format_duration(seg.start),
                "End": format_duration(seg.end),
                "Text": seg.text,
                "Confidence": f"{seg.confidence:.0%}" if seg.confidence > 0 else "—",
            }
            if seg.speaker:
                row["Speaker"] = seg.speaker
            seg_data.append(row)
        st.dataframe(seg_data, use_container_width=True, hide_index=True)

    # Statistics
    with st.expander("\U0001f4ca Statistics"):
        stats = compute_statistics(result)
        ov = stats["overview"]
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Words", ov["total_words"])
        sc2.metric("WPM", ov["words_per_minute"])
        sc3.metric("Speech", ov["speech_duration_formatted"])
        sc4.metric("Silence", f"{ov['silence_percentage']}%")

        conf = stats["confidence"]
        st.caption(f"Average confidence: **{conf['average']:.0%}** | "
                   f"Low confidence segments: **{conf['low_confidence_count']}**")

        if stats["word_frequency"]:
            st.caption("**Top words:** " + ", ".join(f"{w} ({c})" for w, c in stats["word_frequency"][:15]))

        if stats["speaker_stats"]:
            st.subheader("Speaker Stats")
            for sp, data in stats["speaker_stats"].items():
                st.write(f"**{sp}**: {data['duration_formatted']} ({data['percentage']}%) — "
                         f"{data['words']} words, {data['segments']} segments")

    # Downloads
    st.subheader("\u2b07\ufe0f Download")
    ext_map = {"txt": ".txt", "srt": ".srt", "json": ".json", "md": ".md",
               "vtt": ".vtt", "ass": ".ass", "csv": ".csv", "docx": ".docx", "pdf": ".pdf"}
    mime_map = {"txt": "text/plain", "srt": "text/plain", "json": "application/json",
                "md": "text/markdown", "vtt": "text/plain", "ass": "text/plain",
                "csv": "text/csv", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "pdf": "application/pdf"}

    cols = st.columns(min(len(export_formats), 5))
    stem = Path(filename).stem
    for i, fmt in enumerate(export_formats):
        content = export_result(result, fmt)
        with cols[i % len(cols)]:
            st.download_button(
                label=f"\U0001f4e5 {fmt.upper()}",
                data=content,
                file_name=f"{stem}{ext_map.get(fmt, f'.{fmt}')}",
                mime=mime_map.get(fmt, "application/octet-stream"),
                use_container_width=True,
            )


# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.header("\u2699\ufe0f Settings")

    # Page selector
    page = st.radio("Page", ["\U0001f3a4 Transcribe", "\U0001f30d YouTube", "\U0001f50d Search",
                              "\U0001f4da History", "\U0001f4ca Stats"],
                    label_visibility="collapsed")

    st.divider()

    # Quality preset
    use_preset = st.checkbox("Use quality preset", value=True)
    if use_preset:
        preset_options = {k: f"{k.capitalize()} — {v['description']}" for k, v in QUALITY_PRESETS.items()}
        preset_name = st.selectbox("Preset", list(preset_options.keys()), index=1,
                                   format_func=lambda x: preset_options[x])
        preset = QUALITY_PRESETS[preset_name]
        model_name = preset["model"]
        beam_size = preset["beam_size"]
        vad_filter = preset["vad_filter"]
        condition_on_previous = preset["condition_on_previous_text"]
        st.caption(f"Model: `{model_name}` | Beam: `{beam_size}`")
    else:
        model_name = st.selectbox("Model", WHISPER_MODELS, index=WHISPER_MODELS.index("small"))
        beam_size = st.slider("Beam Size", 1, 15, 5)
        vad_filter = st.checkbox("VAD Filter", value=True)
        condition_on_previous = st.checkbox("Condition on previous", value=True)

    st.divider()

    language_label = st.selectbox("Language", list(LANGUAGE_CODES.keys()), index=0)
    language = LANGUAGE_CODES[language_label]

    task = st.selectbox("Task", ["transcribe", "translate"], index=0,
                        help="'translate' converts any language to English")

    export_formats = st.multiselect("Export Formats", sorted(ALL_FORMATS), default=["txt"])
    if not export_formats:
        export_formats = ["txt"]

    st.divider()

    with st.expander("\U0001f527 Advanced"):
        device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
        compute_type = st.selectbox("Compute Type", ["auto", "int8", "float16", "float32"], index=0)
        word_timestamps = st.checkbox("Word timestamps", value=False)
        best_of = st.slider("Best of", 1, 10, 5)
        no_speech_threshold = st.slider("No-speech threshold", 0.0, 1.0, 0.6, 0.05)
        hotwords = st.text_input("Hot words", placeholder="Python Django FastAPI",
                                 help="Space-separated words to prioritize")
        initial_prompt = st.text_input("Initial prompt", placeholder="Podcast sobre tecnologia")
        if not initial_prompt:
            initial_prompt = None
        if not hotwords:
            hotwords = None

    with st.expander("\U0001f3af Features"):
        enable_summary = st.checkbox("Generate AI summary", value=False, help="Requires Ollama running locally")
        enable_chapters = st.checkbox("Detect chapters", value=False, help="Requires Ollama")
        enable_burn_subs = st.checkbox("Burn subtitles into video", value=False)


# ═══════════════════════════════════════════════════════
# PAGE: TRANSCRIBE
# ═══════════════════════════════════════════════════════
if page == "\U0001f3a4 Transcribe":
    st.title("\U0001f3a4 Video Transcription Tool")
    st.write("Upload video or audio files for accurate transcription.")

    uploaded_files = st.file_uploader(
        "Upload media files",
        type=["mp4", "mkv", "avi", "webm", "mov", "flv", "wmv", "m4v",
              "mp3", "wav", "flac", "aac", "ogg", "wma", "m4a", "opus"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("\U0001f680 Transcribe", type="primary", use_container_width=True):
        transcriber = get_transcriber(model_name, device, compute_type)
        transcriber.config.language = language
        transcriber.config.task = task
        transcriber.config.word_timestamps = word_timestamps
        transcriber.config.beam_size = beam_size
        transcriber.config.best_of = best_of
        transcriber.config.vad_filter = vad_filter
        transcriber.config.condition_on_previous_text = condition_on_previous
        transcriber.config.no_speech_threshold = no_speech_threshold
        transcriber.config.initial_prompt = initial_prompt
        transcriber.config.hotwords = hotwords

        for uploaded_file in uploaded_files:
            st.divider()
            st.subheader(f"\U0001f4c4 {uploaded_file.name}")

            with st.status(f"Processing {uploaded_file.name}...", expanded=True) as status:
                st.write("Saving file...")
                temp_path = save_uploaded_file(uploaded_file)

                try:
                    st.write(f"Transcribing with **{model_name}** (beam={beam_size})...")
                    result = transcriber.transcribe_media(temp_path)
                    result.source_file = Path(uploaded_file.name)

                    # Save to DB
                    db_id = save_transcription(result)
                    st.write(f"Saved to history (ID: {db_id})")

                    status.update(label=f"\u2705 {uploaded_file.name} — {result.language} "
                                        f"({result.language_probability:.0%})", state="complete")
                except Exception as e:
                    status.update(label=f"\u274c {uploaded_file.name}", state="error")
                    st.error(f"Failed: {e}")
                    continue
                finally:
                    temp_path.unlink(missing_ok=True)

            display_results(result, export_formats, uploaded_file.name)

            # AI Summary
            if enable_summary:
                with st.expander("\U0001f9e0 AI Summary"):
                    try:
                        from transcript.summary import generate_summary, check_ollama_available
                        if check_ollama_available():
                            with st.spinner("Generating summary..."):
                                summary = generate_summary(result, language=result.language)
                            st.write(f"**{summary.get('title', '')}**")
                            st.write(summary.get("summary", ""))
                            if summary.get("key_points"):
                                st.write("**Key Points:**")
                                for kp in summary["key_points"]:
                                    st.write(f"- {kp}")
                            if summary.get("keywords"):
                                st.write("**Keywords:** " + ", ".join(summary["keywords"]))
                        else:
                            st.warning("Ollama not running. Start it with: `ollama serve`")
                    except Exception as e:
                        st.error(f"Summary error: {e}")

            # Chapters
            if enable_chapters:
                with st.expander("\U0001f4d6 Chapters"):
                    try:
                        from transcript.summary import detect_chapters, check_ollama_available
                        if check_ollama_available():
                            with st.spinner("Detecting chapters..."):
                                chapters = detect_chapters(result, language=result.language)
                            for ch in chapters:
                                st.write(f"**[{ch.get('timestamp', '?')}]** {ch.get('title', '?')}")
                                st.caption(ch.get("summary", ""))
                        else:
                            st.warning("Ollama not running.")
                    except Exception as e:
                        st.error(f"Chapters error: {e}")

            # Burn subtitles
            if enable_burn_subs and uploaded_file.name.rsplit(".", 1)[-1].lower() in {"mp4", "mkv", "avi", "mov", "webm"}:
                with st.expander("\U0001f3ac Burn Subtitles"):
                    try:
                        from transcript.subtitles import burn_subtitles
                        temp_video = save_uploaded_file(uploaded_file)
                        with st.spinner("Burning subtitles into video..."):
                            out_path = burn_subtitles(temp_video, result)
                        st.download_button("\U0001f4e5 Download subtitled video",
                                           data=out_path.read_bytes(),
                                           file_name=f"{Path(uploaded_file.name).stem}_subtitled.mp4",
                                           mime="video/mp4")
                        out_path.unlink(missing_ok=True)
                        temp_video.unlink(missing_ok=True)
                    except Exception as e:
                        st.error(f"Subtitle burn error: {e}")


# ═══════════════════════════════════════════════════════
# PAGE: YOUTUBE
# ═══════════════════════════════════════════════════════
elif page == "\U0001f30d YouTube":
    st.title("\U0001f30d YouTube Transcription")
    st.write("Paste a YouTube URL to download and transcribe.")

    yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

    if yt_url and st.button("\U0001f680 Download & Transcribe", type="primary", use_container_width=True):
        with st.status("Processing YouTube video...", expanded=True) as status:
            try:
                from transcript.youtube import download_audio, get_video_info

                st.write("Getting video info...")
                info = get_video_info(yt_url)
                st.write(f"**{info['title']}** by {info['channel']}")

                st.write("Downloading audio...")
                audio_path, metadata = download_audio(yt_url)

                st.write(f"Transcribing with **{model_name}**...")
                transcriber = get_transcriber(model_name, device, compute_type)
                transcriber.config.language = language
                transcriber.config.task = task
                result = transcriber.transcribe_media(audio_path)
                result.source_file = Path(info["title"])

                db_id = save_transcription(result, metadata=metadata)
                audio_path.unlink(missing_ok=True)

                status.update(label=f"\u2705 {info['title']}", state="complete")
            except Exception as e:
                status.update(label="\u274c Error", state="error")
                st.error(f"Failed: {e}")
                st.stop()

        display_results(result, export_formats, info["title"])


# ═══════════════════════════════════════════════════════
# PAGE: SEARCH
# ═══════════════════════════════════════════════════════
elif page == "\U0001f50d Search":
    st.title("\U0001f50d Search Transcriptions")
    st.write("Search across all past transcriptions with timestamps.")

    query = st.text_input("Search query", placeholder="Type a word or phrase...")

    if query:
        results = search_with_timestamps(query, limit=20)
        if results:
            st.write(f"Found matches in **{len(results)}** transcription(s)")
            for r in results:
                with st.expander(f"\U0001f4c4 {r['source_file']} — {r['language']} — {r['created_at']}"):
                    for seg in r.get("matching_segments", []):
                        st.write(f"**[{format_duration(seg['start'])}]** {seg['text']}")
        else:
            st.info("No results found.")


# ═══════════════════════════════════════════════════════
# PAGE: HISTORY
# ═══════════════════════════════════════════════════════
elif page == "\U0001f4da History":
    st.title("\U0001f4da Transcription History")

    history = list_transcriptions(limit=50)
    if history:
        for r in history:
            dur = format_duration(r['duration']) if r['duration'] else "?"
            st.write(f"**[{r['id']}]** {r['source_file']} | {r['language']} | "
                     f"{r['model']} | {dur} | {r['created_at']}")
    else:
        st.info("No transcriptions yet. Upload a file to get started!")


# ═══════════════════════════════════════════════════════
# PAGE: STATS
# ═══════════════════════════════════════════════════════
elif page == "\U0001f4ca Stats":
    st.title("\U0001f4ca Database Statistics")

    s = get_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transcriptions", s.get("total", 0))
    c2.metric("Total Duration", format_duration(s.get("total_duration") or 0))
    c3.metric("Languages", s.get("languages", 0))
    c4.metric("Models Used", s.get("models", 0))
