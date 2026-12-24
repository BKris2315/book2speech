"""The book queue: books waiting to be narrated, each with the settings it was added with.
Kept on disk, so a queue survives restarts; an interrupted book resumes from its finished chapters."""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from uuid import uuid4

from .voices import app_data

# Options that belong to the book itself, not to the voice or the export.
BOOK_OPTIONS = {"chapter_spec", "pdf_pages", "tags", "cover"}


@dataclass
class QueueItem:
    book: str
    root: str
    options: dict
    title: str
    status: str = "waiting"  # waiting, running, done, failed, stopped
    message: str = ""
    folder: str = ""
    id: str = field(default_factory=lambda: uuid4().hex)

    def render_args(self):
        """Arguments for worker.render: book, output root, options with paths restored."""
        options = dict(self.options)
        if options.get("reference_path"):
            options["reference_path"] = Path(options["reference_path"])
        return Path(self.book), Path(self.root), options

    def summary(self) -> str:
        o = self.options
        voice = ("saved or cloned voice" if o.get("reference_path") else o.get("style_prompt") or o.get("voice") or "default voice")
        files = {"chapters": "a file per chapter", "book": "one file", "both": "chapters + one file"}.get(o.get("layout"), "")
        chapters = f"chapters {o['chapter_spec']}" if o.get("chapter_spec") else "all chapters"
        subtitles = f" · {str(o['subtitle_format']).upper()} subtitles" if o.get("subtitles", "off") != "off" else ""
        return f"{o.get('engine_name')} · {voice} · {str(o.get('output_format', '')).upper()} · {files} · {chapters}{subtitles}"

    def reset_if_interrupted(self):
        if self.status == "running":
            self.status, self.message = "waiting", "Interrupted; resumes from its finished chapters."


def queue_path() -> Path:
    return app_data() / "queue.json"


def save_queue(items: list[QueueItem], path: Path | None = None) -> None:
    path = path or queue_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for item in items:
        entry = asdict(item)
        options = entry["options"] = dict(entry["options"])
        if options.get("reference_path"):
            options["reference_path"] = str(options["reference_path"])
        if options.get("cover"):
            options["cover"] = b64encode(options["cover"]).decode()
        data.append(entry)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    pending.replace(path)


def load_queue(path: Path | None = None) -> list[QueueItem]:
    path = path or queue_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []  # Never let a damaged queue file keep the app from starting.
    items = []
    for entry in data:
        try:
            if not isinstance(entry.get("options"), dict):
                continue
            if entry["options"].get("cover"):
                entry["options"]["cover"] = b64decode(entry["options"]["cover"])
            item = QueueItem(**entry)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue  # Written by another version; skip rather than fail.
        item.reset_if_interrupted()
        items.append(item)
    return items
