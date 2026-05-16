from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document
from ebooklib import ITEM_DOCUMENT, epub
from pypdf import PdfReader

from .chaptering import split_into_chapters
from .models import BookDocument, Chapter
from .selection import parse_index_spec

# Try to import pure-Python MOBI support
try:
    from mobi import extract
    _HAS_MOBI_LIBRARY = True
except ImportError:
    _HAS_MOBI_LIBRARY = False

# Base supported formats (always available)
_BASE_EXTENSIONS = {".txt", ".docx", ".docsx", ".epub", ".pdf"}

# MOBI supported via pure Python mobi library
_MOBI_EXTENSIONS = {".mobi"} if _HAS_MOBI_LIBRARY else set()

# Check if Calibre's ebook-convert is available (for AZW/AZW3 and fallback MOBI)
_HAS_CALIBRE = bool(shutil.which("ebook-convert"))

# Build supported extensions
SUPPORTED_EXTENSIONS = _BASE_EXTENSIONS.copy()
SUPPORTED_EXTENSIONS.update(_MOBI_EXTENSIONS)
if _HAS_CALIBRE:
    SUPPORTED_EXTENSIONS.update({".azw", ".azw3"})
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


def load_book(path: Path, pdf_pages: str | None = None) -> BookDocument:
    ext = path.suffix.lower()
    available = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    if ext not in SUPPORTED_EXTENSIONS:
        msg = f"Unsupported file extension: {ext}\nAvailable formats: {available}"
        raise ValueError(msg)

    if ext == ".txt":
        book = _load_txt(path)
    elif ext in {".docx", ".docsx"}:
        book = _load_docx(path)
    elif ext == ".epub":
        book = _load_epub(path)
    elif ext == ".pdf":
        return _load_pdf(path, page_spec=pdf_pages)
    elif ext == ".mobi" and _HAS_MOBI_LIBRARY:
        book = _load_mobi(path)
    else:
        # .azw/.azw3/.mobi fallback through Calibre
        book = _load_via_calibre(path)

    if pdf_pages and pdf_pages.strip():
        book = _apply_virtual_page_selection(book, page_spec=pdf_pages)
    return book


def _apply_virtual_page_selection(
    book: BookDocument,
    page_spec: str,
    chars_per_page: int = 1800,
    pages_per_chunk: int = 25,
) -> BookDocument:
    """Apply page selection for non-PDF formats using virtual text pages."""
    joined = "\n\n".join(ch.text for ch in book.chapters if ch.text.strip())
    if not joined.strip():
        raise ValueError("No readable text found after loading book.")

    pages = [
        joined[i : i + chars_per_page]
        for i in range(0, len(joined), chars_per_page)
    ]
    if not pages:
        raise ValueError("No virtual pages available for selection.")

    selected_pages = parse_index_spec(page_spec, len(pages))
    if not selected_pages:
        raise ValueError("No valid pages selected.")

    selected_text = "\n\n".join(pages[i - 1] for i in selected_pages if pages[i - 1].strip())
    chapter_pairs = split_into_chapters(selected_text)

    # Prefer chapter-based output when detectable.
    if len(chapter_pairs) > 1:
        chapters = [
            Chapter(index=i + 1, title=title, text=content)
            for i, (title, content) in enumerate(chapter_pairs)
            if content.strip()
        ]
    else:
        # Fallback: batch by page windows (default every 25 pages).
        chapters = []
        for i in range(0, len(selected_pages), pages_per_chunk):
            batch = selected_pages[i : i + pages_per_chunk]
            text = "\n\n".join(pages[p - 1] for p in batch if pages[p - 1].strip())
            if not text.strip():
                continue
            start_page, end_page = batch[0], batch[-1]
            title = (
                f"Pages {start_page}-{end_page}"
                if start_page != end_page
                else f"Page {start_page}"
            )
            chapters.append(Chapter(index=len(chapters) + 1, title=title, text=text))

    if not chapters:
        raise ValueError("Selected pages did not contain enough readable text.")

    return BookDocument(source_path=book.source_path, title=book.title, chapters=chapters)


def _title_from_path(path: Path) -> str:
    return path.stem.replace("_", " ").strip().title()


def _load_txt(path: Path) -> BookDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    chapter_pairs = split_into_chapters(text)
    chapters = [
        Chapter(index=i + 1, title=title, text=content)
        for i, (title, content) in enumerate(chapter_pairs)
    ]
    return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)


def _load_docx(path: Path) -> BookDocument:
    doc = Document(path)
    chunks: list[tuple[str, str]] = []
    current_title = "Chapter 1"
    current_lines: list[str] = []
    chapter_idx = 1

    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue

        style_name = (p.style.name or "").lower()
        is_heading = style_name.startswith("heading")

        if is_heading and current_lines:
            chunks.append((current_title, "\n".join(current_lines).strip()))
            chapter_idx += 1
            current_title = text
            current_lines = []
            continue

        if is_heading and not current_lines:
            current_title = text
            continue

        current_lines.append(text)

    if current_lines:
        chunks.append((current_title, "\n".join(current_lines).strip()))

    chapters = [
        Chapter(index=i + 1, title=title, text=content)
        for i, (title, content) in enumerate(chunks)
        if content
    ]

    return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)


def _load_epub(path: Path) -> BookDocument:
    book = epub.read_epub(str(path))
    chapters: list[Chapter] = []

    idx = 1
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        html = item.get_content()
        soup = BeautifulSoup(html, "html.parser")

        for bad in soup(["script", "style", "nav", "footer"]):
            bad.decompose()

        title_tag = soup.find(["h1", "h2", "title"])
        title = title_tag.get_text(" ", strip=True) if title_tag else f"Chapter {idx}"
        text = soup.get_text("\n", strip=True)

        if len(text.strip()) < 60:
            continue

        chapters.append(Chapter(index=idx, title=title, text=text))
        idx += 1

    if not chapters:
        raise ValueError("No readable chapter content found in EPUB.")

    return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)


def _load_pdf(path: Path, page_spec: str | None = None) -> BookDocument:
    reader = PdfReader(str(path))
    selected_pages = parse_index_spec(page_spec, len(reader.pages))
    if not selected_pages:
        raise ValueError("No valid PDF pages selected.")

    all_text = "\n\n".join((reader.pages[i - 1].extract_text() or "") for i in selected_pages)
    chapter_pairs = split_into_chapters(all_text)
    chapters = [
        Chapter(index=i + 1, title=title, text=content)
        for i, (title, content) in enumerate(chapter_pairs)
    ]
    return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)


def _load_mobi(path: Path) -> BookDocument:
    """Load MOBI files using pure Python mobi library."""
    if not _HAS_MOBI_LIBRARY:
        raise RuntimeError("mobi library not installed. Install with: pip install mobi")
    
    try:
        tempdir = tempfile.mkdtemp(prefix="book2speech_mobi_")
        tempdir_path = Path(tempdir)
        
        # Extract MOBI content
        extract(str(path), str(tempdir_path))
        
        # MOBI extracts to HTML files - look for the main content
        html_file = tempdir_path / "book.html"
        if not html_file.exists():
            # Try to find any HTML file
            html_files = list(tempdir_path.glob("*.html"))
            if not html_files:
                # Try subdirectories
                for subdir in tempdir_path.iterdir():
                    if subdir.is_dir():
                        html_files = list(subdir.glob("*.html"))
                        if html_files:
                            html_file = html_files[0]
                            break
            if not html_files and not html_file.exists():
                raise ValueError("No HTML content extracted from MOBI file.")
            elif html_files and not html_file.exists():
                html_file = html_files[0]
        
        html_content = html_file.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html_content, "html.parser")
        
        # Clean up unwanted elements
        for bad in soup(["script", "style", "nav", "footer"]):
            bad.decompose()
        
        # Extract text
        all_text = soup.get_text("\n", strip=True)
        
        if not all_text.strip():
            raise ValueError("No readable text content found in MOBI file.")
        
        # Split into chapters
        chapter_pairs = split_into_chapters(all_text)
        chapters = [
            Chapter(index=i + 1, title=title, text=content)
            for i, (title, content) in enumerate(chapter_pairs)
        ]
        
        return BookDocument(source_path=path, title=_title_from_path(path), chapters=chapters)
    
    finally:
        # Cleanup temp directory
        import shutil as shutil_cleanup
        if tempdir_path.exists():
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
