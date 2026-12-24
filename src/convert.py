"""Text-first book conversion for audiobook preparation."""
import argparse
from html import escape
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .formats import load_book
from .selection import parse_index_spec

NATIVE = {".txt", ".md", ".html", ".htm", ".docx", ".epub"}
CALIBRE = {".pdf", ".mobi", ".azw3", ".fb2", ".rtf", ".lit"}
OUTPUTS = sorted(ext[1:] for ext in NATIVE | CALIBRE)


def add_filters(parser):
    parser.add_argument("--pages", help="Inclusive pages, e.g. 3-10,15,20-")
    parser.add_argument("--chapters", help="Chapter numbers after page selection, e.g. 1,3-5")
    parser.add_argument("--chapter-pattern", help="Regex for heading lines in TXT or PDF, e.g. '^Scene [0-9]+.*$'")
    parser.add_argument("--join-lines", action="store_true", help="Join wrapped lines inside paragraphs")
    parser.add_argument("--plain", action="store_true", help="Omit headings from TXT or Markdown output")


def prepare(args):
    pattern = re.compile(args.chapter_pattern, re.MULTILINE | re.IGNORECASE) if args.chapter_pattern else None
    book = load_book(args.input, pdf_pages=args.pages, chapter_pattern=pattern)
    indices = set(parse_index_spec(args.chapters, len(book.chapters)))
    if not indices:
        raise ValueError("No matching chapters.")
    book.chapters = [ch for ch in book.chapters if ch.index in indices]
    for ch in book.chapters:
        text = ch.text.replace("\u00ad", "").replace("\u00a0", " ")
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        if args.join_lines:
            text = re.sub(r"(?<=\w)-\n(?=[a-záéíóöőúüű])", "", text)
            text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        ch.text = text.strip()
    return book


def as_text(chapters, plain=False):
    return "\n\n".join(ch.text if plain else f"# {ch.title}\n\n{ch.text}" for ch in chapters) + "\n"


def _section(ch):
    paragraphs = "".join("<p>" + escape(p).replace("\n", "<br/>") + "</p>"
                         for p in ch.text.split("\n\n"))
    return f"<h1>{escape(ch.title)}</h1>{paragraphs}"


def _write_epub(book, path):
    from ebooklib import epub

    doc = epub.EpubBook()
    doc.set_title(book.title)
    doc.set_language("und")
    chapters = []
    for ch in book.chapters:
        section = epub.EpubHtml(title=ch.title, file_name=f"chapter-{ch.index}.xhtml")
        section.content = _section(ch)
        doc.add_item(section)
        chapters.append(section)
    doc.toc = chapters
    doc.spine = chapters
    doc.add_item(epub.EpubNcx())
    doc.add_item(epub.EpubNav())
    epub.write_epub(str(path), doc, {"raise_exceptions": True})


def _write(book, path, plain):
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        path.write_text(as_text(book.chapters, plain), encoding="utf-8")
    elif ext in {".html", ".htm"}:
        body = "\n".join(_section(ch) for ch in book.chapters)
        path.write_text(f'<!doctype html><html><head><meta charset="utf-8"><title>{escape(book.title)}</title>'
                        f'</head><body>{body}</body></html>', encoding="utf-8")
    elif ext == ".docx":
        from docx import Document

        doc = Document()
        for ch in book.chapters:
            doc.add_heading(ch.title, level=1)
            for paragraph in ch.text.split("\n\n"):
                doc.add_paragraph(paragraph)
        doc.save(path)
    elif ext == ".epub":
        _write_epub(book, path)
    elif ext in CALIBRE:
        converter = shutil.which("ebook-convert")
        if not converter:
            raise ValueError(f"{ext} export needs Calibre's ebook-convert on PATH.")
        source = path.with_suffix(".epub")
        _write_epub(book, source)
        flags = ["--no-inline-toc"] if ext in {".mobi", ".azw3"} else []
        subprocess.run([converter, str(source), str(path), *flags], check=True)
    else:
        raise ValueError("Supported outputs: " + ", ".join(OUTPUTS))


def write_book(book, target, plain=False):
    if target.exists():
        raise ValueError(f"Output already exists. Choose a new filename: {target}")
    if plain and target.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("--plain is for TXT and Markdown output.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / ("output" + target.suffix.lower())
        _write(book, pending, plain)
        pending.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="Output file. Its extension selects the format.")
    parser.add_argument("--to", choices=OUTPUTS, help="Output format without a filename. Defaults to txt.")
    add_filters(parser)
    args = parser.parse_args(argv)
    if args.to and args.output:
        parser.error("Choose an output path or --to, not both.")
    target = args.output or args.input.with_suffix("." + (args.to or "txt"))
    if not args.output and target == args.input:
        target = target.with_name(target.stem + ".clean" + target.suffix)
    try:
        book = prepare(args)
        write_book(book, target, args.plain)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, re.error) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(book.chapters)} chapter(s) to {target}")


if __name__ == "__main__":
    main()
