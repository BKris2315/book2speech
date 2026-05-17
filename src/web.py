from __future__ import annotations

import json
import shutil
import threading
import tempfile
import traceback
from pathlib import Path
from typing import Generator

import gradio as gr
from .audio import write_audio
from .tts_engines import create_engine, list_engine_voices

from .formats import get_available_formats, get_calibre_status
from .pipeline import convert_book_stream

DEFAULT_STYLE = (
    "A warm, emotionally expressive audiobook narrator with natural pauses, "
    "clear diction, and gentle dramatic emphasis when appropriate."
)

DEFAULT_PREVIEW_TEXT = {
    "hu": "Ez egy hangelőnézet az aktuálisan kiválasztott hanghoz.",
    "de": "Dies ist eine Sprachvorschau für die aktuell ausgewählte Stimme.",
    "es": "Esta es una vista previa de voz para la voz seleccionada.",
    "en": "This is a voice preview for the currently selected voice.",
}

_STOP_EVENT = threading.Event()


def _zip_dir(source_dir: Path) -> Path:
    archive_base = source_dir.parent / source_dir.name
    zip_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=str(source_dir)))
    return zip_path


def _read_manifest(manifest_path: Path) -> str:
    if not manifest_path.exists():
        return "Manifest not found."
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    title = data.get("title", "Unknown")
    engine = data.get("engine", "Unknown")
    chapters = data.get("chapters", [])
    lines = [
        f"Title: {title}",
        f"Engine: {engine}",
        f"Chapters generated: {len(chapters)}",
        "",
    ]
    for ch in chapters:
        lines.append(f"{ch.get('index', '?'):>3} | {ch.get('title', 'Untitled')} -> {ch.get('file', '')}")
    return "\n".join(lines)


def _chapter_file_choices(manifest_path: Path) -> list[tuple[str, str]]:
    if not manifest_path.exists():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = manifest_path.parent
    out: list[tuple[str, str]] = []
    for ch in data.get("chapters", []):
        label = f"{int(ch.get('index', 0)):03d} - {ch.get('title', 'Untitled')}"
        file_path = out_dir / str(ch.get("file", ""))
        if file_path.exists():
            out.append((label, str(file_path)))
    return out


def _preview_text(language: str) -> str:
    return DEFAULT_PREVIEW_TEXT.get(language.strip().lower(), DEFAULT_PREVIEW_TEXT["en"])


def preview_voice(
    engine: str,
    model_name: str,
    style: str,
    voice: str,
    speed: float,
    lang_code: str,
    language: str,
):
    selected_engine = engine.strip().lower()
    selected_voice = voice.strip()
    if not selected_voice:
        selected_voice = "Ana Florence" if selected_engine == "xtts" else "af_heart"

    # For non-English targets, prefer XTTS for Kokoro inputs only.
    # Do not auto-switch Parler when the user explicitly selected it.
    if language.strip().lower() != "en" and selected_engine in {"kokoro"}:
        selected_engine = "xtts"
        if not voice.strip() or voice.strip() == "af_heart":
            selected_voice = "Ana Florence"

    engine_impl = create_engine(
        selected_engine,
        style_prompt=style,
        model_name=model_name.strip() or None,
        voice=selected_voice,
        speed=float(speed),
        lang_code=lang_code.strip() or "a",
        language=language,
    )
    audio, sample_rate = engine_impl.synthesize(_preview_text(language))
    preview_dir = Path(tempfile.mkdtemp(prefix="book2speech_voice_preview_"))
    preview_path = preview_dir / "voice_preview.wav"
    write_audio(preview_path, audio, sample_rate, output_format="wav")
    return str(preview_path)


def generate_audiobook(
    file_path: str,
    output_root: str,
    engine: str,
    model_name: str,
    style: str,
    voice: str,
    speed: float,
    lang_code: str,
    language: str,
    max_chars: int,
    output_format: str,
    chapter_spec: str,
    page_spec: str,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> Generator[tuple[object, ...], None, None]:
    try:
        _STOP_EVENT.clear()
        if not file_path:
            yield "Please upload a supported book file first.", None, gr.update(), None, "Please upload a supported book file first."
            return

        src = Path(file_path)
        out_root = Path(output_root).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        logs: list[str] = []
        total_chapters = 0
        out_dir: Path | None = None
        manifest_path: Path | None = None
        resolved_engine = engine.strip().lower()
        resolved_voice = voice.strip()
        if not resolved_voice:
            resolved_voice = "Ana Florence" if resolved_engine == "xtts" else "af_heart"

        # Kokoro is English-first. For non-English targets, auto-switch Kokoro to XTTS.
        # Do NOT auto-switch Parler if the user explicitly selected it.
        if language.strip().lower() != "en" and resolved_engine in {"kokoro"}:
            logs.append(
                f"Language '{language}' is best supported by XTTS. "
                f"Auto-switching engine from '{resolved_engine}' to 'xtts'."
            )
            resolved_engine = "xtts"
            if not voice.strip() or voice.strip() == "af_heart":
                resolved_voice = "Ana Florence"

        logs.append(f"Starting conversion for: {src.name}")
        yield "\n".join(logs), None, gr.update(choices=[], value=None), None, "\n".join(logs)

        for event in convert_book_stream(
            input_path=src,
            output_root=out_root,
            engine_name=resolved_engine,
            style_prompt=style,
            model_name=model_name.strip() or None,
            voice=resolved_voice,
            speed=float(speed),
            lang_code=lang_code.strip() or "a",
            language=language,
            max_chunk_chars=int(max_chars),
            output_format=output_format,
            chapter_spec=chapter_spec.strip() or None,
            pdf_pages=page_spec.strip() or None,
        ):
            if _STOP_EVENT.is_set():
                logs.append("Stop requested. Ending generation and finalizing available output.")
                break

            event_type = str(event.get("type"))

            if event_type == "start":
                total_chapters = int(event.get("total_chapters", 0))
                out_dir = Path(str(event.get("output_dir", out_root)))
                logs.append(f"Loaded book: {event.get('title', 'Unknown')} ({total_chapters} chapters)")
                progress(0.0, desc="Book loaded")
                yield "\n".join(logs[-50:]), None, gr.update(), None, "\n".join(logs[-50:])

            elif event_type == "segment_done":
                chapter_pos = int(event.get("chapter_position", 1))
                total_segments = max(1, int(event.get("total_segments", 1)))
                segment_idx = int(event.get("segment_index", 1))
                if total_chapters > 0:
                    overall = ((chapter_pos - 1) + (segment_idx / total_segments)) / total_chapters
                    progress(min(1.0, max(0.0, overall)), desc=f"Chapter {chapter_pos}/{total_chapters}")
                logs.append(
                    f"Synthesized segment {segment_idx}/{total_segments} for chapter {chapter_pos}: "
                    f"{event.get('chapter_title', '')}"
                )
                yield "\n".join(logs[-50:]), None, gr.update(), None, "\n".join(logs[-50:])

            elif event_type == "segment_start":
                chapter_pos = int(event.get("chapter_position", 1))
                total_segments = max(1, int(event.get("total_segments", 1)))
                segment_idx = int(event.get("segment_index", 1))
                seg_chars = int(event.get("segment_chars", 0))
                logs.append(
                    f"Rendering segment {segment_idx}/{total_segments} for chapter {chapter_pos} "
                    f"({seg_chars} chars): {event.get('chapter_title', '')}"
                )
                yield "\n".join(logs[-50:]), None, gr.update(), None, "\n".join(logs[-50:])

            elif event_type == "chapter_done":
                chapter_pos = int(event.get("chapter_position", 1))
                logs.append(
                    f"Finished chapter {chapter_pos}/{max(1, total_chapters)} -> {event.get('file', '')}"
                )
                yield "\n".join(logs[-50:]), None, gr.update(), None, "\n".join(logs[-50:])

            elif event_type == "chapter_skipped":
                logs.append(
                    f"Skipped chapter {event.get('chapter_position', '?')}: {event.get('chapter_title', '')}"
                )
                yield "\n".join(logs[-50:]), None, gr.update(), None

            elif event_type == "complete":
                manifest_path = Path(str(event.get("manifest_path", "")))
                logs.append(
                    f"Completed: {int(event.get('chapters_generated', 0))} chapter files generated."
                )
                progress(1.0, desc="Done")

        if out_dir is None:
            yield "Failed: Conversion did not return an output directory.", None, gr.update(), None, "Failed: Conversion did not return an output directory."
            return

        zip_path = _zip_dir(out_dir)
        if manifest_path is None:
            manifest_path = out_dir / "manifest.json"

        summary = _read_manifest(manifest_path)
        choices = _chapter_file_choices(manifest_path)
        first_audio = choices[0][1] if choices else None
        final_status = f"Done. Output directory: {out_dir}\n\n{summary}"
        yield (
            final_status,
            str(zip_path),
            gr.update(choices=choices, value=first_audio, interactive=True),
            first_audio,
            final_status,
        )
    except Exception as exc:  # pragma: no cover
        err = "\n".join(traceback.format_exception_only(type(exc), exc)).strip()
        yield f"Failed: {err}", None, gr.update(), None, f"Failed: {err}"


def request_stop() -> str:
    _STOP_EVENT.set()
    return "Stop requested. Waiting for current generation step to complete..."


def select_chapter_audio(chapter_file: str) -> str | None:
    if not chapter_file:
        return None
    chapter_path = Path(chapter_file)
    if chapter_path.exists():
        return str(chapter_path)
    return None


def build_ui() -> gr.Blocks:
    # Get available formats
    available_formats = sorted(get_available_formats())
    calibre_status = get_calibre_status()
    
    with gr.Blocks(title="Book2Speech") as demo:
        gr.Markdown("# Book2Speech\nUpload a book and generate chapter-wise expressive audiobook files.")
        
        # Show format availability
        format_info = f"**Supported formats:** {', '.join(f for f in available_formats)}"
        if not calibre_status["available"]:
            format_info += f"\n\n⚠️ {calibre_status['message']}"
        gr.Markdown(format_info)

        with gr.Row():
            with gr.Column(scale=2):
                file_input = gr.File(
                    label="Book file",
                    file_types=available_formats,
                    type="filepath",
                )
                output_root = gr.Textbox(
                    label="Output folder",
                    value="./output",
                    placeholder="Folder where chapter WAV files should be written",
                )
                engine = gr.Dropdown(
                    choices=["parler", "kokoro", "xtts", "f5", "moss", "supertonic"],
                    value="parler",
                    label="Engine",
                )
                model_name = gr.Textbox(
                    label="Model override (optional, mostly for Parler)",
                    value="",
                    placeholder="Example: parler-tts/parler-tts-mini-v1",
                )
                style = gr.Textbox(
                    label="Narration style (Parler)",
                    value=DEFAULT_STYLE,
                    lines=3,
                )
            with gr.Column(scale=1):
                # Pre-populate voice choices for the default engine to avoid Gradio validation errors
                _default_engine = "parler"
                _default_voices = [v.get("id") for v in list_engine_voices(_default_engine) if v.get("id")]
                _default_value = ""
                if _default_engine == "xtts":
                    _default_value = next((c for c in _default_voices if c == "Ana Florence"), _default_voices[0] if _default_voices else "")
                elif _default_engine == "kokoro":
                    _default_value = next((c for c in _default_voices if c == "af_heart"), _default_voices[0] if _default_voices else "")

                voice = gr.Dropdown(
                    label="Voice preset / Speaker",
                    choices=_default_voices,
                    value=_default_value,
                    interactive=True,
                    allow_custom_value=True,
                )
                speed = gr.Slider(
                    label="Speed",
                    minimum=0.7,
                    maximum=1.3,
                    value=1.0,
                    step=0.05,
                )
                lang_code = gr.Textbox(
                    label="Language code (Kokoro)",
                    value="a",
                )
                language = gr.Dropdown(
                    label="Language (XTTS)",
                    choices=["en", "es", "de", "hu"],
                    value="en",
                )
                max_chars = gr.Slider(
                    label="Max chars per chunk",
                    minimum=300,
                    maximum=1400,
                    value=900,
                    step=50,
                )
                output_format = gr.Dropdown(
                    choices=["wav", "mp3"],
                    value="wav",
                    label="Output format",
                )
                chapter_spec = gr.Textbox(
                    label="Chapter selection (optional)",
                    value="",
                    placeholder="Examples: 1,3,5-8",
                )
                page_spec = gr.Textbox(
                    label="Page selection (optional)",
                    value="",
                    placeholder="Examples: 1-20,25 (PDF = real pages; others = virtual pages)",
                )

        with gr.Row():
            run_btn = gr.Button("Generate audiobook", variant="primary")
            stop_btn = gr.Button("Stop generation", variant="stop")
            preview_btn = gr.Button("Preview voice")
        status = gr.Textbox(label="Status / Summary", lines=12)
        download_zip = gr.File(label="Download ZIP (chapters + manifest)")
        chapter_select = gr.Dropdown(label="Preview chapter", choices=[], interactive=True)
        chapter_audio = gr.Audio(label="Chapter preview", type="filepath")
        voice_preview = gr.Audio(label="Voice preview", type="filepath")
        terminal = gr.Textbox(label="Terminal (background logs)", lines=16)

        def _update_voice_choices(selected_engine: str):
            selected = (selected_engine or "").strip().lower()
            voices = list_engine_voices(selected)
            choices = [v.get("id") for v in voices if v.get("id")]
            default = ""
            if selected == "xtts":
                default = next((c for c in choices if c == "Ana Florence"), choices[0] if choices else "")
            if selected == "kokoro":
                default = next((c for c in choices if c == "af_heart"), choices[0] if choices else "")
            if selected in {"supertonic", "supertone"}:
                default = next((c for c in choices if c == "M1"), choices[0] if choices else "")
            return gr.update(choices=choices, value=default)

        engine.change(fn=_update_voice_choices, inputs=[engine], outputs=[voice])

        run_btn.click(
            fn=generate_audiobook,
            inputs=[
                file_input,
                output_root,
                engine,
                model_name,
                style,
                voice,
                speed,
                lang_code,
                language,
                max_chars,
                output_format,
                chapter_spec,
                page_spec,
            ],
            outputs=[status, download_zip, chapter_select, chapter_audio, terminal],
        )

        stop_btn.click(
            fn=request_stop,
            inputs=[],
            outputs=[status, terminal],
        )

        preview_btn.click(
            fn=preview_voice,
            inputs=[engine, model_name, style, voice, speed, lang_code, language],
            outputs=[voice_preview],
        )

        chapter_select.change(
            fn=select_chapter_audio,
            inputs=[chapter_select],
            outputs=[chapter_audio],
        )

    return demo


def main() -> None:
    app = build_ui()
    app.queue(default_concurrency_limit=1)
    app.launch(server_name="0.0.0.0", server_port=8200)


if __name__ == "__main__":
    main()
