from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import convert_book
from .tts_engines import list_engine_models, list_engine_voices
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="book2speech",
        description="Convert books (txt/docx/epub/pdf/azw/azw3/mobi) into per-chapter audiobook files (WAV/MP3).",
    )
    p.add_argument("input", type=Path, nargs="?", help="Path to the book file")
    p.add_argument("--output", type=Path, default=Path("./output"), help="Output folder")
    p.add_argument(
        "--engine",
        choices=["parler", "kokoro", "xtts", "moss", "supertonic", "supertronic"],
        default="parler",
        help="TTS engine backend",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Optional model name override for the selected engine",
    )
    p.add_argument(
        "--style",
        default=(
            "A warm, emotionally expressive audiobook narrator with natural pauses, "
            "clear diction, and gentle dramatic emphasis when appropriate."
        ),
        help="Style prompt guiding emotion, pacing, and tone.",
    )
    p.add_argument(
        "--voice",
        default="af_heart",
        help="Voice/speaker preset (Kokoro: af_heart, XTTS: Ana Florence)",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier",
    )
    p.add_argument(
        "--lang-code",
        default="a",
        help="Kokoro language code (default: a)",
    )
    p.add_argument(
        "--language",
        choices=["en", "es", "de", "hu"],
        default="en",
        help="Content language (used by multilingual engines like XTTS)",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=900,
        help="Max characters per TTS generation chunk",
    )
    p.add_argument(
        "--format",
        choices=["wav", "mp3"],
        default="wav",
        help="Output audio format per chapter",
    )
    p.add_argument(
        "--chapters",
        default=None,
        help="Chapter selection spec, e.g. '1,3,5-8'",
    )
    p.add_argument(
        "--pages",
        default=None,
        help="Page selection spec, e.g. '1-20,25' (PDF = real pages, other formats = virtual pages)",
    )
    p.add_argument(
        "--list-models",
        action="store_true",
        help="Print supported engines and default model IDs",
    )
    p.add_argument(
        "--list-voices",
        action="store_true",
        help="Print known voice presets for --engine",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_models:
        print(json.dumps(list_engine_models(), indent=2))
        return

    if args.list_voices:
        print(json.dumps(list_engine_voices(args.engine), indent=2))
        return

    if args.input is None:
        raise SystemExit("Please provide an input file, or use --list-models / --list-voices.")

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    resolved_voice = (args.voice or "").strip()
    # Determine available voices for the engine and validate the provided voice
    available = [v.get("id") for v in list_engine_voices(args.engine) if v.get("id")]
    # Default per-engine voice
    defaults = {"xtts": "Ana Florence", "kokoro": "af_heart", "parler": ""}
    if not resolved_voice:
        resolved_voice = defaults.get(args.engine, "")
    else:
        if available:
            if resolved_voice not in available:
                print(
                    f"Warning: voice '{resolved_voice}' is not available for engine '{args.engine}'. "
                    f"Falling back to default '{defaults.get(args.engine, '')}'.",
                    file=sys.stderr,
                )
                resolved_voice = defaults.get(args.engine, "")
        else:
            # No known voice list for this engine; accept user value but warn
            print(
                f"Note: no preset voice list available for engine '{args.engine}'. Using '{resolved_voice}'.",
                file=sys.stderr,
            )

    out_dir = convert_book(
        input_path=args.input,
        output_root=args.output,
        engine_name=args.engine,
        style_prompt=args.style,
        model_name=args.model,
        voice=resolved_voice,
        speed=args.speed,
        lang_code=args.lang_code,
        language=args.language,
        max_chunk_chars=args.max_chars,
        output_format=args.format,
        chapter_spec=args.chapters,
        pdf_pages=args.pages,
    )
    print(f"Done. Audio chapters written to: {out_dir}")


if __name__ == "__main__":
    main()
