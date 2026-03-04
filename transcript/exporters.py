import json
from pathlib import Path

from transcript import ExportError
from transcript.transcriber import TranscriptionResult
from transcript.utils import format_timestamp, format_duration, seconds_to_ass_time


# ── TXT ──────────────────────────────────────────────
def export_txt(result: TranscriptionResult) -> str:
    lines = []
    for seg in result.segments:
        ts = format_timestamp(seg.start).split(".")[0]
        speaker = f" [{seg.speaker}]" if seg.speaker else ""
        lines.append(f"[{ts}]{speaker} {seg.text}")
    return "\n".join(lines)


# ── SRT ──────────────────────────────────────────────
def export_srt(result: TranscriptionResult) -> str:
    blocks = []
    for i, seg in enumerate(result.segments, start=1):
        start = format_timestamp(seg.start, decimal_marker=",")
        end = format_timestamp(seg.end, decimal_marker=",")
        speaker = f"[{seg.speaker}] " if seg.speaker else ""
        blocks.append(f"{i}\n{start} --> {end}\n{speaker}{seg.text}\n")
    return "\n".join(blocks)


# ── VTT (WebVTT) ────────────────────────────────────
def export_vtt(result: TranscriptionResult) -> str:
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(result.segments, start=1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        speaker = f"<v {seg.speaker}>" if seg.speaker else ""
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(f"{speaker}{seg.text}")
        lines.append("")
    return "\n".join(lines)


# ── ASS (Advanced SubStation Alpha) ─────────────────
def export_ass(result: TranscriptionResult) -> str:
    header = """[Script Info]
Title: Transcription
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,1,2,10,10,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""

    lines = [header]
    for seg in result.segments:
        start = seconds_to_ass_time(seg.start)
        end = seconds_to_ass_time(seg.end)
        speaker = seg.speaker or ""
        lines.append(f"Dialogue: 0,{start},{end},Default,{speaker},0,0,0,,{seg.text}")
    return "\n".join(lines)


# ── CSV ──────────────────────────────────────────────
def export_csv(result: TranscriptionResult) -> str:
    import csv
    import io

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "start", "end", "start_formatted", "end_formatted",
                     "text", "speaker", "confidence", "no_speech_prob"])
    for seg in result.segments:
        writer.writerow([
            seg.id,
            round(seg.start, 3),
            round(seg.end, 3),
            format_timestamp(seg.start).split(".")[0],
            format_timestamp(seg.end).split(".")[0],
            seg.text,
            seg.speaker or "",
            seg.confidence,
            seg.no_speech_prob,
        ])
    return output.getvalue()


# ── JSON ─────────────────────────────────────────────
def export_json(result: TranscriptionResult) -> str:
    data = {
        "metadata": {
            "source_file": str(result.source_file),
            "language": result.language,
            "language_probability": getattr(result, "language_probability", None),
            "model": result.model_name,
            "task": result.task,
            "duration_seconds": result.duration,
            "duration_formatted": format_duration(result.duration),
        },
        "text": result.text,
        "segments": [
            {
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "speaker": seg.speaker,
                "confidence": seg.confidence,
                "no_speech_prob": seg.no_speech_prob,
            }
            for seg in result.segments
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False)


# ── Markdown ─────────────────────────────────────────
def export_markdown(result: TranscriptionResult) -> str:
    filename = Path(result.source_file).name
    duration = format_duration(result.duration)
    lang_prob = getattr(result, "language_probability", None)
    lang_info = f"{result.language}"
    if lang_prob is not None:
        lang_info += f" ({lang_prob:.0%})"
    task_info = " (translated)" if result.task == "translate" else ""

    lines = [
        f"# Transcription: {filename}{task_info}",
        "",
        f"**Language:** {lang_info} | **Model:** {result.model_name} | **Duration:** {duration}",
        "",
        "---",
        "",
    ]
    for seg in result.segments:
        ts = format_timestamp(seg.start).split(".")[0]
        speaker = f" **{seg.speaker}:**" if seg.speaker else ""
        lines.append(f"**[{ts}]**{speaker} {seg.text}")
        lines.append("")
    return "\n".join(lines)


# ── DOCX ─────────────────────────────────────────────
def export_docx(result: TranscriptionResult) -> bytes:
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor
    except ImportError:
        raise ExportError("python-docx not installed. Run: pip install python-docx")

    doc = Document()
    doc.add_heading(f"Transcription: {Path(result.source_file).name}", level=1)

    lang_prob = getattr(result, "language_probability", None)
    lang_info = f"{result.language}" + (f" ({lang_prob:.0%})" if lang_prob else "")
    doc.add_paragraph(
        f"Language: {lang_info} | Model: {result.model_name} | "
        f"Duration: {format_duration(result.duration)}"
    )
    doc.add_paragraph("")

    for seg in result.segments:
        p = doc.add_paragraph()
        ts = format_timestamp(seg.start).split(".")[0]
        run_ts = p.add_run(f"[{ts}] ")
        run_ts.bold = True
        run_ts.font.color.rgb = RGBColor(100, 100, 100)
        run_ts.font.size = Pt(9)

        if seg.speaker:
            run_sp = p.add_run(f"{seg.speaker}: ")
            run_sp.bold = True
            run_sp.font.size = Pt(11)

        run_text = p.add_run(seg.text)
        run_text.font.size = Pt(11)

    import io
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# ── PDF ──────────────────────────────────────────────
def export_pdf(result: TranscriptionResult) -> bytes:
    try:
        from fpdf import FPDF
    except ImportError:
        raise ExportError("fpdf2 not installed. Run: pip install fpdf2")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, f"Transcription: {Path(result.source_file).name}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "", 10)
    lang_prob = getattr(result, "language_probability", None)
    lang_info = f"{result.language}" + (f" ({lang_prob:.0%})" if lang_prob else "")
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Language: {lang_info} | Model: {result.model_name} | "
             f"Duration: {format_duration(result.duration)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    for seg in result.segments:
        ts = format_timestamp(seg.start).split(".")[0]
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.write(6, f"[{ts}] ")

        if seg.speaker:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(0, 0, 0)
            pdf.write(6, f"{seg.speaker}: ")

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 6, seg.text)
        pdf.ln(2)

    return pdf.output()


# ── Dispatcher ───────────────────────────────────────
EXPORTERS = {
    "txt": export_txt,
    "srt": export_srt,
    "vtt": export_vtt,
    "ass": export_ass,
    "csv": export_csv,
    "json": export_json,
    "md": export_markdown,
}

BINARY_EXPORTERS = {
    "docx": export_docx,
    "pdf": export_pdf,
}

ALL_FORMATS = list(EXPORTERS.keys()) + list(BINARY_EXPORTERS.keys())


def export_result(result: TranscriptionResult, fmt: str) -> str | bytes:
    if fmt in EXPORTERS:
        return EXPORTERS[fmt](result)
    if fmt in BINARY_EXPORTERS:
        return BINARY_EXPORTERS[fmt](result)
    raise ExportError(f"Unsupported format: {fmt}. Supported: {ALL_FORMATS}")


def save_result(result: TranscriptionResult, fmt: str, output_path: Path) -> Path:
    content = export_result(result, fmt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        output_path.write_bytes(content)
    else:
        output_path.write_text(content, encoding="utf-8")
    return output_path
