from __future__ import annotations

import re
from pathlib import Path


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-") or "book"


def sanitize_filename(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[\\/:*?\"<>|]", "", value).strip()
    value = re.sub(r"\s+", " ", value)
    if not value:
        value = "chapter"
    return value[:max_len].rstrip()


def ensure_output_dir(base: Path, name: str) -> Path:
    out = base / slugify(name)
    out.mkdir(parents=True, exist_ok=True)
    return out
