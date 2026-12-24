from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup

from .chaptering import split_into_chapters
from .models import BookDocument, Chapter
from .selection import page_ranges

# Try to import pure-Python MOBI support
try:
    from mobi import extract
    _HAS_MOBI_LIBRARY = True
except ImportError:
    _HAS_MOBI_LIBRARY = False

# Base supported formats (always available)
_BASE_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".docx", ".docsx", ".epub", ".pdf"}

# MOBI supported via pure Python mobi library
_MOBI_EXTENSIONS = {".mobi"} if _HAS_MOBI_LIBRARY else set()

# Check if Calibre's ebook-convert is available (for AZW/AZW3 and fallback MOBI)
_HAS_CALIBRE = bool(shutil.which("ebook-convert"))

# Build supported extensions
SUPPORTED_EXTENSIONS = _BASE_EXTENSIONS.copy()
SUPPORTED_EXTENSIONS.update(_MOBI_EXTENSIONS)
if _HAS_CALIBRE:
    SUPPORTED_EXTENSIONS.update({".azw", ".azw3", ".fb2", ".rtf", ".odt", ".lit", ".pdb"})
    # Calibre is better for MOBI if available
    if ".mobi" not in SUPPORTED_EXTENSIONS:
        SUPPORTED_EXTENSIONS.add(".mobi")


def get_available_formats() -> set[str]:
    """Get the set of currently available file formats."""
    return SUPPORTED_EXTENSIONS.copy()


def get_calibre_status() -> dict[str, bool | str]:
    """Get Calibre availability status."""
    mobi_method = "mobi library" if _HAS_MOBI_LIBRARY else "Calibre"
    msg = f"✓ MOBI supported via {mobi_method}"
    
    if _HAS_CALIBRE:
        msg = "✓ Calibre available - AZW/AZW3/MOBI supported"
    elif _HAS_MOBI_LIBRARY:
        msg = "✓ MOBI supported via pure Python library. AZW/AZW3 require Calibre: sudo apt install calibre"
    else:
        msg = "MOBI, AZW/AZW3 require Calibre or mobi library: sudo apt install calibre"
    
    return {
        "available": _HAS_CALIBRE or _HAS_MOBI_LIBRARY,
        "mobi_available": _HAS_MOBI_LIBRARY,
        "calibre_available": _HAS_CALIBRE,
        "message": msg
    }


VIRTUAL_PAGE_CHARS = 1800


def load_book(path: Path, pdf_pages: str | None = None, *,
              chapter_pattern: re.Pattern | None = None) -> BookDocument:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported input {ext}. Available formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    if ext == ".pdf":
        return _load_pdf(path, pdf_pages, chapter_pattern)
    if ext == ".txt":
        text = path.read_text(encoding="utf-8-sig")
        book = _document(path, split_into_chapters(text, pattern=chapter_pattern))
    elif ext in {".html", ".htm", ".md"}:
        html = path.read_bytes()
        if ext == ".md":
            from markdown import markdown
            html = markdown(html.decode("utf-8-sig"))
        book = _document(path, _html_chapters(html))
    elif ext in {".docx", ".docsx"}:
        book = _load_docx(path)
    elif ext == ".epub":
        book = _load_epub(path)
    elif ext == ".mobi" and _HAS_MOBI_LIBRARY:
        book = _load_mobi(path)
    else:
        book = _load_via_calibre(path)
    if book.source_path != path:
        book.source_path = path
        book.title = _title_from_path(path)
    if chapter_pattern is not None and ext != ".txt":
        raise ValueError("Custom chapter patterns apply to TXT and PDF. Convert other formats to TXT first.")
    return _apply_virtual_page_selection(book, pdf_pages)


def _title_from_path(path: Path) -> str:
    return path.stem.replace("_", " ").strip().title()


def _document(path, pairs):
    chapters = [Chapter(i, title, body) for i, (title, body) in enumerate(pairs, 1)]
    if not chapters:
        raise ValueError("No readable text found. Scanned books may need OCR first.")
    return BookDocument(path, _title_from_path(path), chapters)


def _apply_virtual_page_selection(book, page_spec, chars_per_page=VIRTUAL_PAGE_CHARS):
    # Measure chapter bodies in a shared coordinate system. Never concatenate
    # separated ranges or inject a newline in the middle of a continuous span.
    length = sum(len(ch.text) for ch in book.chapters) + 2 * (len(book.chapters) - 1)
    total = (length + chars_per_page - 1) // chars_per_page
    ranges = page_ranges(page_spec, total)
    book.page_count = total
    book.page_kind = "virtual"
    if ranges == [(1, total)]:
        return book
    chapters = []
    offset = 0
    for ch in book.chapters:
        for first, last in ranges:
            start = max(0, (first - 1) * chars_per_page - offset)
            end = min(len(ch.text), last * chars_per_page - offset)
            if start >= end:
                continue
            excerpt = ch.text[start:end].strip()
            if excerpt:
                title = ch.title
                if len(ranges) > 1:
                    title += f" (pp. {first}–{last})" if first != last else f" (p. {first})"
                chapters.append(Chapter(len(chapters) + 1, title, excerpt))
        offset += len(ch.text) + 2
    if not chapters:
        raise ValueError("No readable text on the selected pages.")
    book.chapters = chapters
    return book


def _load_docx(path: Path) -> BookDocument:
    from docx import Document

    lines = []
    document = Document(path)
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            heading = (paragraph.style.name or "").lower().startswith(("heading", "címsor"))
            lines.append(("# " if heading else "") + text)
    book = _document(path, split_into_chapters("\n\n".join(lines)))
    book.author = (document.core_properties.author or "").strip()
    return book


def _html_chapters(html, fallback="Chapter 1"):
    if isinstance(html, bytes):
        try:
            html = html.decode("utf-8-sig")
        except UnicodeDecodeError:
            pass  # Let BeautifulSoup detect legacy HTML encodings.
    soup = BeautifulSoup(html, "html.parser")
    for bad in soup(["script", "style", "nav", "footer", "head"]):
        bad.decompose()
    body = soup.body or soup
    for br in body.find_all("br"):
        br.replace_with("\n")
    for tag in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "div", "section", "tr"]):
        tag.insert_before("\n")
        tag.insert_after("\n")
        if tag.name.startswith("h"):
            tag.insert(0, "# ")
    text = body.get_text().strip()
    if not text:
        return []
    pairs = split_into_chapters(text)
    if len(pairs) == 1 and pairs[0][1] == text:
        return [(fallback, text)]
    return pairs


def _load_epub(path: Path) -> BookDocument:
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(path))
    items = (book.get_item_with_id(key) for key, _ in book.spine) if book.spine else book.get_items_of_type(ITEM_DOCUMENT)
    pairs = []
    for item in items:
        if item is not None and item.get_type() == ITEM_DOCUMENT:
            pairs.extend(_html_chapters(item.get_content(), f"Chapter {len(pairs) + 1}"))
    document = _document(path, pairs)
    document.title = _epub_text(book, "title") or document.title
    document.author = _epub_text(book, "creator")
    document.cover = _epub_cover(book)
    return document


def _epub_text(book, name):
    values = book.get_metadata("DC", name)
    return values[0][0].strip() if values and values[0][0] else ""


def _epub_cover(book):
    from ebooklib import ITEM_COVER, ITEM_IMAGE

    item = next(iter(book.get_items_of_type(ITEM_COVER)), None)
    if item is None:  # EPUB 2: <meta name="cover" content="image-id"/>, filed as "cover" or as "meta".
        for entries in (book.metadata or {}).values():
            for key, values in entries.items():
                for _, attributes in values:
                    if key == "cover" or (attributes or {}).get("name") == "cover":
                        item = item or book.get_item_with_id((attributes or {}).get("content", ""))
    if item is None:
        item = next((image for image in book.get_items_of_type(ITEM_IMAGE)
                     if "cover" in image.get_name().lower()), None)
    return item.get_content() if item is not None else None


def _load_pdf(path: Path, page_spec=None, chapter_pattern=None) -> BookDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    total = len(reader.pages)
    pairs = []
    ranges = page_ranges(page_spec, total)
    for first, last in ranges:
        text = "\n\n".join(reader.pages[i].extract_text() or "" for i in range(first - 1, last))
        sections = split_into_chapters(text, pattern=chapter_pattern)
        if len(sections) == 1 and sections[0][1] == text.strip() and page_spec:
            title = f"Pages {first}–{last}" if first != last else f"Page {first}"
            sections = [(title, text.strip())]
        pairs.extend(sections)
    book = _document(path, pairs)
    book.page_count = total
    book.page_kind = "PDF"
    book.author = str((reader.metadata or {}).get("/Author") or "").strip()
    return book


def _load_mobi(path: Path) -> BookDocument:
    """Load MOBI files using pure Python mobi library."""
    if not _HAS_MOBI_LIBRARY:
        raise RuntimeError("mobi library not installed. Install with: pip install mobi")
    
    tempdir_path: Path | None = None
    try:
        extracted_dir, extracted_file = extract(str(path))
        tempdir_path = Path(extracted_dir)
        extracted_path = Path(extracted_file)

        if extracted_path.suffix.lower() == ".epub":
            return _load_epub(extracted_path)

        if extracted_path.suffix.lower() == ".pdf":
            return _load_pdf(extracted_path)

        if extracted_path.suffix.lower() != ".html":
            html_candidates = list(tempdir_path.rglob("*.html"))
            if not html_candidates:
                raise ValueError("No HTML or EPUB content extracted from MOBI file.")
            extracted_path = html_candidates[0]

        html_content = extracted_path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html_content, "html.parser")

        for bad in soup(["script", "style", "nav", "footer"]):
            bad.decompose()

        all_text = soup.get_text("\n", strip=True)

        if not all_text.strip():
            raise ValueError("No readable text content found in MOBI file.")

        chapter_pairs = split_into_chapters(all_text)
        chapters = [
            Chapter(index=i + 1, title=title, text=content)
            for i, (title, content) in enumerate(chapter_pairs)
        ]

        return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)
    
    finally:
        # Cleanup temp directory
        import shutil as shutil_cleanup
        if tempdir_path and tempdir_path.exists():
            shutil_cleanup.rmtree(tempdir_path, ignore_errors=True)


def _load_via_calibre(path: Path) -> BookDocument:
    converter = shutil.which("ebook-convert")
    if not converter:
        msg = "AZW/AZW3/MOBI conversion needs Calibre's `ebook-convert` command in PATH."
        if path.suffix.lower() in {".azw", ".azw3"}:
            msg += "\nInstall with: sudo apt install calibre"
        elif path.suffix.lower() == ".mobi" and not _HAS_MOBI_LIBRARY:
            msg = "MOBI files require either: (1) pip install mobi, or (2) sudo apt install calibre"
        raise RuntimeError(msg)

    with tempfile.TemporaryDirectory(prefix="book2speech_") as tmp:
        tmp_epub = Path(tmp) / "converted.epub"
        subprocess.run(
            [converter, str(path), str(tmp_epub)],
            check=True,
            capture_output=True,
            text=True,
        )
        return _load_epub(tmp_epub)
