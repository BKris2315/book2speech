from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import convert_book
from .reference import VoiceReference
from .tts_engines import CLONING, list_engine_models, list_engine_voices


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="book2speech",
        description="Convert books (txt/docx/epub/pdf/azw/azw3/mobi) into per-chapter audiobook files (WAV/MP3).",
    )
    p.add_argument("input", type=Path, nargs="?", help="Path to the book file")
    p.add_argument("--output", type=Path, default=Path("./output"), help="Output folder")
    p.add_argument(
        "--engine",
        choices=[m["engine"] for m in list_engine_models()] + ["supertronic"],
        default="omnivoice",
        help="TTS engine backend",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Optional model name override for the selected engine, or the address of a ZONOS server",
    )
    p.add_argument("--ref-audio", type=Path, help="OmniVoice or ZONOS reader sample (WAV, FLAC or MP3)")
    p.add_argument("--ref-text", default="", help="Exact sample transcript. Omit to use local Whisper.")
    p.add_argument("--flexible-chunks", action="store_true",
                   help="Allow up to 20%% beyond --max-chars to reach a nearer sentence end.")
    p.add_argument("--steps", type=int, default=32, help="OmniVoice diffusion steps (16 fast, 32 standard)")
    p.add_argument(
        "--style",
        default=None,
        help="OmniVoice attributes e.g. female, low pitch; Parler description; "
             "or ZONOS server controls e.g. raspy=3, deep=2",
    )
    p.add_argument(
        "--voice",
        default="",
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

    if args.engine == "xtts" and args.language not in {"en", "hu", "de", "es"}:
        parser.error("XTTS supports en, hu, de and es in this app.")
    reference = None
    if args.ref_text and not args.ref_audio:
        parser.error("--ref-text requires --ref-audio.")
    if args.ref_audio:
        if args.engine not in CLONING or args.voice or (args.style and args.engine != "zonos"):
            parser.error("--ref-audio requires OmniVoice or ZONOS without --style or --voice.")
        try:
            reference = VoiceReference.from_path(args.ref_audio, args.ref_text)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    available = [v["id"] for v in list_engine_voices(args.engine)]
    resolved_voice = args.voice.strip()
    if available and resolved_voice not in available and not reference:
        if resolved_voice:
            print(f"Unknown preset '{resolved_voice}'. Using '{available[0]}'.", file=sys.stderr)
        resolved_voice = available[0]
    if args.engine == "omnivoice" and resolved_voice:
        parser.error("Use --style for OmniVoice voice design.")
    style = args.style or ("A warm, expressive audiobook narrator." if args.engine == "parler" else "")

    out_dir = convert_book(
        input_path=args.input,
        output_root=args.output,
        engine_name=args.engine,
        style_prompt=style,
        steps=args.steps,
        reference=reference,
        flexible_chunks=args.flexible_chunks,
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
