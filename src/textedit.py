"""Text clean-up for books before narration, and saving an edited book.
Each fix returns the new text and how many places it changed, so the editor can report it."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .utils import slugify
from .voices import app_data

LOWER = "a-záéíóöőúüűàâäçèêëîïôœùûÿñ"
UPPER = "A-ZÁÉÍÓÖŐÚÜŰÀÂÄÇÈÊËÎÏÔŒÙÛŸÑ"


def tidy(text: str) -> str:
    """Always safe: soft hyphens, odd spaces, trailing blanks, runs of empty lines."""
    text = text.replace("\r\n", "\n").replace("­", "").replace(" ", " ").replace("​", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def join_hyphens(text: str) -> tuple[str, int]:
    """Words broken across lines with a hyphen: legen-\\ndává → legendává."""
    return re.subn(rf"(?<=[{LOWER}])-[ \t]*\n[ \t]*(?=[{LOWER}])", "", text)


def join_lines(text: str) -> tuple[str, int]:
    """Lines wrapped inside a paragraph become one line; empty lines still separate paragraphs."""
    return re.subn(r"(?<!\n)[ \t]*\n[ \t]*(?!\n)", " ", text)


def separate_words(text: str) -> tuple[str, int]:
    """A lower-case letter glued to a capitalised word, a common PDF fault: egyesekHarmadik.
    Names written like McDonald are changed too, so review the result."""
    return re.subn(rf"(?<=[{LOWER}])(?=[{UPPER}][{LOWER}])", " ", text)


def drop_page_numbers(text: str) -> tuple[str, int]:
    """Lines holding only a page number, such as 12, - 12 -, or [12]."""
    return re.subn(r"(?m)^[ \t]*[-–—\[(]?[ \t]*\d{1,4}[ \t]*[-–—\])]?[ \t]*(?:\n|$)", "", text)


FIXES = {
    "Join hyphenated words": join_hyphens,
    "Join broken lines": join_lines,
    "Separate glued words": separate_words,
    "Remove page numbers": drop_page_numbers,
}


def replace_all(text: str, find: str, replacement: str, *, regex: bool = False,
                match_case: bool = False) -> tuple[str, int]:
    if not find:
        return text, 0
    pattern = re.compile(find if regex else re.escape(find), 0 if match_case else re.IGNORECASE)
    return pattern.subn(replacement if regex else replacement.replace("\\", "\\\\"), text)


def book_text(chapters: list[tuple[str, str]]) -> str:
    """A TXT with # headings, which load_book reads back as the same chapters."""
    blocks = []
    for i, (title, body) in enumerate(chapters, 1):
        title = " ".join(title.split()) or f"Chapter {i}"
        body = re.sub(r"(?m)^([ \t]*)#+(?=[ \t])", r"\1", tidy(body))  # A line starting "# " would open a chapter.
        if body:
            blocks.append(f"# {title}\n\n{body}")
    if not blocks:
        raise ValueError("The book has no text left.")
    return "\n\n".join(blocks) + "\n"


def save_edited(source: Path, chapters: list[tuple[str, str]]) -> Path:
    """Store the edited book beside the app's data; the original file is never changed."""
    text = book_text(chapters)
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    folder = app_data() / "edited"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{slugify(Path(source).stem)}-{digest}.txt"
    target.write_text(text, encoding="utf-8")
    return target
