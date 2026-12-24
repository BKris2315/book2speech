from __future__ import annotations

import re
from typing import Iterator

DEFAULT_CHAPTER_REGEX = re.compile(
    r"(?im)^[ \t]*(?:chapter[ \t]+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)|book[ \t]+\w+|part[ \t]+\w+|prologue|epilogue|előszó|utószó|"
    r"(?:\d+\.?|[ivxlcdm]+\.?|első|\w+dik)[ \t]+(?:fejezet|rész|könyv)|fejezet[ \t]+\d+)\b.*$"
)


MARKED_HEADING = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+(.+)$")


def split_into_chapters(raw_text: str, fallback_title: str = "Chapter",
                        pattern: re.Pattern | None = None) -> list[tuple[str, str]]:
    text = raw_text.replace("\r\n", "\n")
    if pattern is None:
        pattern = MARKED_HEADING if MARKED_HEADING.search(text) else DEFAULT_CHAPTER_REGEX
    matches = list(pattern.finditer(text))

    if not matches:
        clean = text.strip()
        return [(f"{fallback_title} 1", clean)] if clean else []

    chapters: list[tuple[str, str]] = []
    opening = text[:matches[0].start()].strip()
    if opening:
        chapters.append((f"{fallback_title} 0", opening))
    for i, match in enumerate(matches):
        title = match.group(1 if pattern is MARKED_HEADING else 0).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            chapters.append((title, content))

    return chapters or [(f"{fallback_title} 1", text.strip())]


# Include closing quotes and brackets in the spoken sentence, including Hungarian „…”.
_END = re.compile(r"""(?P<mark>[.!?…。？！]+)["'”’»›“«)\]}]*(?=\s|$)""")
_ABBREVIATION = re.compile(
    r"(?i)(?:^|\s|[„“(])(?:dr|prof|ifj|id|özv|pl|kb|ún|vö|ill|u|sz|"
    r"mr|mrs|ms|st|jr|sr|e\.g|i\.e|[A-ZÁÉÍÓÖŐÚÜŰ]|\d+)$"
)
_CLAUSE = re.compile(r"[,;:–—](?=\s)|\n\s*\n")


def _sentence_ends(text: str, start: int, limit: int) -> Iterator[int]:
    # Inspect the real following character so a truncated decimal isn't a period.
    for match in _END.finditer(text, start, min(len(text), limit + 2)):
        if match.end() > limit:
            break
        if match["mark"] == "." and _ABBREVIATION.search(text[max(start, match.start() - 20):match.start()]):
            continue
        yield match.end()


def split_for_tts(text: str, max_chars: int = 900, *, flexible: bool = False) -> list[str]:
    """Prefer the nearest sentence ending. Flexible chunks may run 20% long."""
    if max_chars < 1:
        raise ValueError("Chunk size must be positive.")
    text = text.strip()
    chunks = []
    start = 0
    capacity = max_chars + (max_chars // 5 if flexible else 0)
    while len(text) - start > max_chars:
        target = start + max_chars
        limit = start + capacity
        ends = _sentence_ends(text, start, limit)
        cut = min(ends, key=lambda end: abs(end - target), default=None)
        if cut is None:
            # With no sentence end, prefer a nearby clause, then a word boundary.
            clauses = _CLAUSE.finditer(text, start + max_chars // 2, target + 1)
            cut = max((m.start() if m[0].startswith("\n") else m.end()
                       for m in clauses if m.end() <= target), default=None)
            if cut is None:
                cut = max((m.start() for m in re.finditer(r"\s+", text[start:target+1])),
                          default=max_chars) + start
        chunks.append(text[start:cut].rstrip())
        start = cut
        while start < len(text) and text[start].isspace():
            start += 1
    if start < len(text):
        chunks.append(text[start:])
    return chunks
