from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from tqdm import tqdm

from .audio import join_segments, write_audio
from .chaptering import split_for_tts
from .formats import load_book
from .selection import parse_index_spec
from .tts_engines import create_engine
import torch
from .utils import ensure_output_dir, sanitize_filename


def convert_book_stream(
    input_path: Path,
    output_root: Path,
    engine_name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    max_chunk_chars: int = 900,
    output_format: str = "wav",
    chapter_spec: str | None = None,
    pdf_pages: str | None = None,
) -> Iterator[dict[str, object]]:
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
    # Enforce GPU usage when CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = create_engine(
        engine_name,
        style_prompt=style_prompt,
        model_name=model_name,
        voice=voice,
        speed=speed,
        lang_code=lang_code,
        language=language,
        device=device,
    )

    out_dir = ensure_output_dir(output_root, book.title)
    fmt = output_format.strip().lower()
    if fmt not in {"wav", "mp3"}:
        raise ValueError("output_format must be one of: wav, mp3")

    manifest: dict[str, object] = {
        "title": book.title,
        "source": str(book.source_path),
        "engine": engine_name,
        "model_name": model_name,
        "voice": voice,
        "speed": speed,
        "lang_code": lang_code,
        "language": language,
        "style_prompt": style_prompt,
        "output_format": fmt,
        "chapter_selection": chapter_spec,
        "pdf_page_selection": pdf_pages,
        "chapters": [],
    }

    total_chapters = len(book.chapters)
    yield {
        "type": "start",
        "title": book.title,
        "total_chapters": total_chapters,
        "output_dir": str(out_dir),
    }

    for chapter_pos, ch in enumerate(tqdm(book.chapters, desc="Generating audio per chapter"), start=1):
        segments = split_for_tts(ch.text, max_chars=max_chunk_chars)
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

        rendered = []
        sample_rate = 0
        total_segments = len(segments)
        for seg_idx, seg in enumerate(segments, start=1):
            yield {
                "type": "segment_start",
                "chapter_index": ch.index,
                "chapter_position": chapter_pos,
                "total_chapters": total_chapters,
                "segment_index": seg_idx,
                "total_segments": total_segments,
                "chapter_title": ch.title,
                "segment_chars": len(seg),
            }
            audio, sr = engine.synthesize(seg)
            rendered.append(audio)
            sample_rate = sr
            yield {
                "type": "segment_done",
                "chapter_index": ch.index,
                "chapter_position": chapter_pos,
                "total_chapters": total_chapters,
                "segment_index": seg_idx,
                "total_segments": total_segments,
                "chapter_title": ch.title,
            }

        chapter_audio = join_segments(rendered, sample_rate=sample_rate)
        chapter_name = f"{ch.index:03d}_{sanitize_filename(ch.title)}.{fmt}"
        chapter_path = out_dir / chapter_name
        write_audio(chapter_path, chapter_audio, sample_rate, output_format=fmt)

        manifest["chapters"].append(
            {
                "index": ch.index,
                "title": ch.title,
                "chunks": len(segments),
                "file": chapter_name,
                "sample_rate": sample_rate,
            }
        )

        yield {
            "type": "chapter_done",
            "chapter_index": ch.index,
            "chapter_position": chapter_pos,
            "total_chapters": total_chapters,
            "chapter_title": ch.title,
            "file": chapter_name,
        }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    yield {
        "type": "complete",
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "chapters_generated": len(manifest["chapters"]),
    }


def convert_book(
    input_path: Path,
    output_root: Path,
    engine_name: str,
    style_prompt: str,
    model_name: str | None = None,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang_code: str = "a",
    language: str = "en",
    max_chunk_chars: int = 900,
    output_format: str = "wav",
    chapter_spec: str | None = None,
    pdf_pages: str | None = None,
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
    ):
        if event.get("type") == "start":
            out_dir = Path(str(event["output_dir"]))

    if out_dir is None:
        raise RuntimeError("Conversion did not produce an output directory.")
    return out_dir
