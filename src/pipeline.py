from __future__ import annotations

from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
import shutil
import sys
from time import perf_counter
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from tqdm import tqdm

from .audio import ChapterWriter
from .chaptering import split_for_tts
from .export import FORMATS, LAYOUTS, encode, merge, needs_ffmpeg, wav_info
from .subtitles import MODES, SUBTITLE_FORMATS, captions, render as render_subtitles, silences
from .formats import load_book
from .narrator import LOADERS
from .reference import VoiceReference
from .selection import parse_index_spec
from .tts_engines import create_engine
from .utils import ensure_output_dir, sanitize_filename, slugify


def convert_book_stream(
    input_path: Path,
    output_root: Path,
    engine_name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    max_chunk_chars: int = 900,
    output_format: str = "wav",
    chapter_spec: str | None = None,
    pdf_pages: str | None = None,
    steps: int = 32,
    engine_factory=create_engine,
    flexible_chunks: bool = False,
    reference: VoiceReference | None = None,
    bitrate: int | None = None,
    layout: str = "chapters",
    chapter_gap: float = 2.0,
    master: bool = False,
    tags: dict[str, str] | None = None,
    cover: bytes | None = None,
    runs: bool = False,
    subtitles: str = "off",
    subtitle_format: str = "srt",
) -> Iterator[dict[str, object]]:
    """Narrate a book. layout: "chapters" (a file per chapter), "book" (one file with
    chapter marks) or "both". With runs, each book gets dated run folders, and an
    unfinished run with the same voice settings is resumed instead of started anew."""
    book = load_book(input_path, pdf_pages=pdf_pages)

    # If chaptering did not produce multiple chapters, treat as "no chapters available".
    chapters_available = len(book.chapters) > 1

    # If user requested a chapter selection but the book has no detectable chapters,
    # ignore the chapter selection and fall back to full-document or page-interval behavior.
    if chapter_spec and chapter_spec.strip() and not chapters_available:
        yield {
            "type": "warning",
            "message": (
                "Chapter selection ignored: the book does not contain multiple detected chapters. "
                "Falling back to full-document or page-interval processing."
            ),
            "title": book.title,
        }
        chapter_spec = None

    selected_chapter_indices = parse_index_spec(chapter_spec, len(book.chapters))
    if not selected_chapter_indices:
        raise ValueError("No valid chapters selected.")
    selected = set(selected_chapter_indices)
    book.chapters = [ch for ch in book.chapters if ch.index in selected]
    fmt = output_format.strip().lower()
    if fmt not in FORMATS:
        raise ValueError(f"output_format must be one of: {', '.join(FORMATS)}")
    if FORMATS[fmt].book_only:
        layout = "book"
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of: {', '.join(LAYOUTS)}")
    if subtitles not in MODES or subtitle_format not in SUBTITLE_FORMATS:
        raise ValueError(f"subtitles must be one of {', '.join(MODES)}; formats: {', '.join(SUBTITLE_FORMATS)}")
    if needs_ffmpeg(fmt, master) and not shutil.which("ffmpeg"):
        raise RuntimeError(f"Install ffmpeg for {FORMATS[fmt].label} export or loudness mastering, or select WAV.")
    if max_chunk_chars < 1:
        raise ValueError("Chunk size must be positive.")
    if engine_name in LOADERS:
        model_name = model_name or LOADERS[engine_name].MODEL

    # Everything that shapes the narration itself. Rendered chapters are reused only under the same voice.
    voice_key = dict(engine=engine_name, model=model_name, voice=voice, speed=speed, lang_code=lang_code,
                     language=language, steps=steps, style=style_prompt, chunk=max_chunk_chars,
                     flexible=flexible_chunks, reference=reference and sha256(
                         reference.data + (reference.transcript or "").encode()).hexdigest())
    tags = {"title": book.title, "author": book.author, **{k: v for k, v in (tags or {}).items() if v}}
    # Named after the book's title, not its file: an edited copy continues the original's runs.
    out_dir = run_folder(output_root, tags["title"], voice_key) if runs else ensure_output_dir(output_root, tags["title"])
    parts = out_dir / ".parts"
    parts.mkdir(exist_ok=True)
    (parts / "voice.json").write_text(json.dumps(voice_key), encoding="utf-8")
    manifest_path = out_dir / "manifest.json"
    forget_outputs(out_dir, manifest_path)  # A resumed run re-encodes them, maybe in a new format.
    cover = cover or book.cover
    manifest: dict[str, object] = {
        "title": tags["title"],
        "author": tags["author"],
        "source": input_path.name,
        "engine": engine_name,
        "model_name": model_name,
        "voice": "reference" if reference else voice,
        "flexible_chunks": flexible_chunks,
        "max_chunk_chars": max_chunk_chars,
        "steps": steps if engine_name == "omnivoice" else None,
        "speed": speed,
        "lang_code": lang_code,
        "language": language,
        "style_prompt": style_prompt,
        "output_format": fmt,
        "bitrate": (bitrate or FORMATS[fmt].default) if FORMATS[fmt].bitrates else None,
        "layout": layout,
        "loudness_mastering": master,
        "subtitles": None if subtitles == "off" else subtitle_format,
        "chapter_selection": chapter_spec,
        "pdf_page_selection": pdf_pages,
        "page_count": book.page_count,
        "page_kind": book.page_kind,
        "chapters": [],
    }

    plan = []
    for ch in book.chapters:
        segments = split_for_tts(ch.text, max_chars=max_chunk_chars, flexible=flexible_chunks)
        key = sha256(json.dumps([voice_key, ch.text]).encode()).hexdigest()[:16]
        plan.append((ch, segments, parts / f"{ch.index:03d}-{key}.wav"))
    total_chapters = len(book.chapters)
    yield {
        "type": "start",
        "title": tags["title"],
        "total_chapters": total_chapters,
        "output_dir": str(out_dir),
        "total_chars": sum(len(seg) for _, segments, part in plan if not part.exists() for seg in segments),
        "cached_chapters": sum(part.exists() for *_, part in plan),
    }

    engine = fitted = None
    rendered = []
    for chapter_pos, (ch, segments, part) in enumerate(
            tqdm(plan, desc="Generating audio per chapter", disable=sys.stderr is None), start=1):
        if not segments:
            yield {
                "type": "chapter_skipped",
                "chapter_index": ch.index,
                "chapter_position": chapter_pos,
                "total_chapters": total_chapters,
                "chapter_title": ch.title,
                "reason": "empty_after_chunking",
            }
            continue

        started = perf_counter()
        cached = part.exists()
        if not cached:
            if engine is None:  # Not before it is needed: a fully rendered book resumes without a model.
                engine = engine_factory(engine_name, style_prompt=style_prompt, model_name=model_name,
                                        voice=voice, speed=speed, lang_code=lang_code,
                                        language=language, steps=steps, reference=reference)
                fitted = getattr(engine, "limit", None)
            timing = []
            with closing(ChapterWriter()) as writer:
                for seg_idx, seg in enumerate(segments, start=1):
                    progress = dict(chapter_index=ch.index, chapter_position=chapter_pos,
                                    total_chapters=total_chapters, chapter_title=ch.title,
                                    segment_index=seg_idx, total_segments=len(segments))
                    yield dict(progress, type="segment_start", segment_chars=len(seg))
                    audio, rate = engine.synthesize(seg)
                    start, end = writer.append(audio, rate)
                    timing.append(dict(text=seg, start=start, end=end, silences=silences(audio, rate)))
                    limit = getattr(engine, "limit", None)
                    if limit != fitted:
                        fitted = limit
                        yield {"type": "warning", "message": f"Chunks reduced to {limit} characters to fit in GPU memory."}
                    yield dict(progress, type="segment_done")
                # Timing first, then the audio, written whole or not at all: a part always comes complete.
                part.with_suffix(".json").write_text(json.dumps(timing), encoding="utf-8")
                writer.export(part)

        rate, frames = wav_info(part)
        rendered.append((ch.title, part))
        subtitle_name = None
        chapter_name = None
        if layout != "book":
            chapter_name = f"{ch.index:03d}_{sanitize_filename(ch.title)}{FORMATS[fmt].suffix}"
            chapter_tags = dict(title=ch.title, album=tags["title"], artist=tags["author"],
                                album_artist=tags["author"], composer=tags.get("narrator", ""),
                                genre="Audiobook", track=f"{chapter_pos}/{total_chapters}")
            encode(part, out_dir / chapter_name, fmt, bitrate, master=master, tags=chapter_tags, cover=cover)
            cues = chapter_cues(part, subtitles)
            if cues:
                subtitle_name = Path(chapter_name).stem + "." + subtitle_format
                (out_dir / subtitle_name).write_text(render_subtitles(cues, subtitle_format), encoding="utf-8")
        seconds = round(frames / rate, 3)
        elapsed = round(perf_counter() - started, 3)
        manifest["chapters"].append(
            {
                "index": ch.index,
                "title": ch.title,
                "chunks": len(segments),
                "file": chapter_name,
                "sample_rate": rate,
                "seconds": seconds,
                "render_seconds": elapsed,
                "reused": cached,
                "subtitle_file": subtitle_name,
            }
        )
        write_manifest(manifest_path, manifest)
        yield {
            "type": "chapter_done",
            "seconds": seconds,
            "render_seconds": elapsed,
            "chapter_index": ch.index,
            "chapter_position": chapter_pos,
            "total_chapters": total_chapters,
            "chapter_title": ch.title,
            "file": chapter_name,
            "subtitle_file": subtitle_name,
            "reused": cached,
        }

    if not manifest["chapters"]:
        raise ValueError("No readable chapters.")
    if layout != "chapters":
        yield {"type": "book_start", "title": tags["title"]}
        merged = parts / "book.wav"
        marks = merge(rendered, merged, chapter_gap)
        book_name = sanitize_filename(tags["title"]) + FORMATS[fmt].suffix
        book_tags = dict(title=tags["title"], album=tags["title"], artist=tags["author"],
                         album_artist=tags["author"], composer=tags.get("narrator", ""), genre="Audiobook")
        encode(merged, out_dir / book_name, fmt, bitrate, master=master, tags=book_tags, chapters=marks, cover=cover)
        manifest["book_file"] = book_name
        if subtitles != "off":
            cues = [cue for (_, part), (_, start, _) in zip(rendered, marks)
                    for cue in chapter_cues(part, subtitles, start / 1000) or []]
            if cues:
                manifest["book_subtitle_file"] = Path(book_name).stem + "." + subtitle_format
                (out_dir / manifest["book_subtitle_file"]).write_text(render_subtitles(cues, subtitle_format), encoding="utf-8")
        write_manifest(manifest_path, manifest)
        yield {"type": "book_done", "file": book_name, "seconds": round(marks[-1][2] / 1000, 3)}
    shutil.rmtree(parts)  # Finished: nothing left to resume.
    yield {
        "type": "complete",
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "chapters_generated": len(manifest["chapters"]),
    }


def run_folder(root: Path, title: str, voice_key: dict) -> Path:
    """The newest unfinished run of this book with the same voice settings, or a new run."""
    book_dir = root / slugify(title)
    for state in sorted(book_dir.glob("*/.parts/voice.json"), reverse=True):
        try:
            if json.loads(state.read_text(encoding="utf-8")) == voice_key:
                return state.parent.parent
        except (OSError, ValueError):
            continue
    run = book_dir / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_") + uuid4().hex[:6])
    run.mkdir(parents=True)
    return run


def forget_outputs(out_dir: Path, manifest_path: Path) -> None:
    try:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    names = [c.get(key) for c in old.get("chapters", []) for key in ("file", "subtitle_file")]
    names += [old.get("book_file"), old.get("book_subtitle_file")]
    for name in filter(None, names):
        if Path(name).name == name:  # Only plain names inside this folder.
            (out_dir / name).unlink(missing_ok=True)


def chapter_cues(part: Path, mode: str, offset: float = 0.0):
    """Subtitle cues of a rendered chapter, from the timing saved beside it. None when off, or for
    parts rendered before timing was kept."""
    if mode == "off":
        return None
    try:
        timing = json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return captions(timing, mode, offset)


def write_manifest(path: Path, manifest: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def convert_book(
    input_path: Path,
    output_root: Path,
    engine_name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    max_chunk_chars: int = 900,
    output_format: str = "wav",
    chapter_spec: str | None = None,
    pdf_pages: str | None = None,
    steps: int = 32,
    flexible_chunks: bool = False,
    reference: VoiceReference | None = None,
) -> Path:
    out_dir: Path | None = None
    for event in convert_book_stream(
        input_path=input_path,
        output_root=output_root,
        engine_name=engine_name,
        style_prompt=style_prompt,
        model_name=model_name,
        voice=voice,
        speed=speed,
        lang_code=lang_code,
        language=language,
        max_chunk_chars=max_chunk_chars,
        output_format=output_format,
        chapter_spec=chapter_spec,
        pdf_pages=pdf_pages,
        steps=steps,
        flexible_chunks=flexible_chunks,
        reference=reference,
    ):
        if event.get("type") == "start":
            out_dir = Path(str(event["output_dir"]))

    if out_dir is None:
        raise RuntimeError("Conversion did not produce an output directory.")
    return out_dir
