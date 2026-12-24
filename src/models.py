from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Chapter:
    index: int
    title: str
    text: str


@dataclass(slots=True)
class BookDocument:
    source_path: Path
    title: str
    chapters: list[Chapter] = field(default_factory=list)
    page_count: int = 0
    page_kind: str = "virtual"
    author: str = ""
    cover: bytes | None = None
