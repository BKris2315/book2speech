from __future__ import annotations

import re

DEFAULT_CHAPTER_REGEX = re.compile(
    r"(?im)^\s*(chapter\s+\d+|book\s+\w+|part\s+\w+|prologue|epilogue)\b.*$"
)


def split_into_chapters(raw_text: str, fallback_title: str = "Chapter") -> list[tuple[str, str]]:
    text = raw_text.replace("\r\n", "\n")
    matches = list(DEFAULT_CHAPTER_REGEX.finditer(text))

    if not matches:
        clean = text.strip()
        return [(f"{fallback_title} 1", clean)] if clean else []

    chapters: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        title = match.group(0).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            chapters.append((title, content))

    return chapters


def split_for_tts(text: str, max_chars: int = 900) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_len = 0

    for p in paragraphs:
        if len(p) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if current_len + len(s) > max_chars:
                    flush()
                current.append(s)
                current_len += len(s) + 1
            continue

        if current_len + len(p) > max_chars:
            flush()

        current.append(p)
        current_len += len(p) + 2

    flush()
    return chunks
