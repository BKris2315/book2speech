"""Review and export a book as a marked TXT, numbered chapter files and a JSON index."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .convert import add_filters, as_text, prepare
from .utils import sanitize_filename


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="New directory for the prepared book")
    parser.add_argument("--list", action="store_true", help="Print chapter names and word counts without writing files")
    add_filters(parser)
    args = parser.parse_args(argv)
    try:
        book = prepare(args)
        print(f"{book.title} · {book.page_count} {book.page_kind} pages in source")
        entries = []
        for ch in book.chapters:
            words = len(ch.text.split())
            filename = f"chapters/{ch.index:03d}_{sanitize_filename(ch.title)}.txt"
            entries.append(dict(index=ch.index, title=ch.title, words=words, file=filename))
            print(f"{ch.index:03d}  {words:>7} words  {ch.title}")
        if args.list:
            return

        target = args.output or args.input.with_name(args.input.stem + "-prepared")
        if target.exists():
            raise ValueError(f"Choose a new output directory. {target} already exists.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            root = Path(tmp) / "prepared"
            (root / "chapters").mkdir(parents=True)
            (root / "book.txt").write_text(as_text(book.chapters, args.plain), encoding="utf-8")
            for ch, entry in zip(book.chapters, entries):
                (root / entry["file"]).write_text(ch.text + "\n", encoding="utf-8")
            index = dict(title=book.title, source=args.input.name, page_count=book.page_count,
                         page_kind=book.page_kind, pages=args.pages, chapters=entries)
            (root / "manifest.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
            root.rename(target)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, re.error) as exc:
        parser.error(str(exc))
    print(f"Prepared {target / 'book.txt'} and {len(entries)} chapter file(s).")


if __name__ == "__main__":
    main()
