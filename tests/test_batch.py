import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.batch import QueueItem, load_queue, queue_path, save_queue

COVER = b"\x89PNG\r\n\x1a\n\x00\xffcover"


def item(title, **changes):
    options = dict(engine_name="omnivoice", output_format="mp3", layout="book", chapter_spec="1-3",
                   tags={"title": title, "narrator": "Kata"}, cover=None)
    options.update(changes.pop("options", {}))
    return QueueItem(f"/books/{title}.epub", "/out", options, title, **changes)


class QueueFileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "nested" / "queue.json"

    def test_round_trip_with_cover_and_reference(self):
        items = [item("Egy", options={"cover": COVER, "reference_path": Path("/voices/Kata.wav")}),
                 item("Kettő", status="done", message="3 chapter(s)", folder="/out/ketto/run"),
                 item("Három", status="failed", message="CUDA error")]
        save_queue(items, self.path)
        self.assertIsInstance(items[0].options["cover"], bytes)  # Saving leaves the queue in memory alone.
        self.assertIsInstance(items[0].options["reference_path"], Path)
        stored = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertIsInstance(stored[0]["options"]["cover"], str)

        loaded = load_queue(self.path)
        self.assertEqual([vars(i) for i in loaded][1:], [vars(i) for i in items][1:])
        self.assertEqual(loaded[0].id, items[0].id)
        self.assertEqual(loaded[0].options["cover"], COVER)
        book, root, options = loaded[0].render_args()
        self.assertEqual((book, root), (Path("/books/Egy.epub"), Path("/out")))
        self.assertEqual(options["reference_path"], Path("/voices/Kata.wav"))
        self.assertEqual(options["tags"], {"title": "Egy", "narrator": "Kata"})
        self.assertNotIn("reference_path", loaded[1].render_args()[2])

    def test_interrupted_items_wait_again(self):
        save_queue([item("Egy", status="running", message="40%"), item("Kettő", status="stopped")], self.path)
        first, second = load_queue(self.path)
        self.assertEqual(first.status, "waiting")
        self.assertIn("Interrupted", first.message)
        self.assertEqual(second.status, "stopped")

    def test_missing_or_bad_file(self):
        self.assertEqual(load_queue(self.path), [])
        self.path.parent.mkdir(parents=True)
        for content in ["", "{not json", '[{"book": ', "{}", "null", "5", '"text"']:
            with self.subTest(content):
                self.path.write_text(content, encoding="utf-8")
                self.assertEqual(load_queue(self.path), [])

    def test_malformed_entries_are_skipped(self):
        good = json.loads(json.dumps(vars(item("Jó"))))
        self.path.parent.mkdir(parents=True)
        for name, bad in [("not an object", "text"), ("missing options", {"book": "a", "root": "b", "title": "c"}),
                          ("unknown field", dict(good, colour="red")), ("options not an object", dict(good, options="x")),
                          ("options null", dict(good, options=None))]:
            with self.subTest(name):
                self.path.write_text(json.dumps([bad, good]), encoding="utf-8")
                self.assertEqual([i.title for i in load_queue(self.path)], ["Jó"])

    def test_write_is_atomic(self):
        save_queue([item("Egy")], self.path)
        before = self.path.read_bytes()
        real = Path.write_text

        def crash(path, text, *args, **kwargs):
            real(path, text[: len(text) // 2], *args, **kwargs)
            raise OSError("disk full")

        with patch.object(Path, "write_text", crash), self.assertRaises(OSError):
            save_queue([item("Egy"), item("Kettő")], self.path)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual([i.title for i in load_queue(self.path)], ["Egy"])
        save_queue([item("Kettő")], self.path)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ["queue.json"])

    def test_summary_names_subtitles(self):
        self.assertNotIn("subtitles", item("Egy").summary())
        self.assertNotIn("subtitles", item("Egy", options={"subtitles": "off", "subtitle_format": "srt"}).summary())
        self.assertIn("VTT subtitles", item("Egy", options={"subtitles": "phrase", "subtitle_format": "vtt"}).summary())

    def test_default_location(self):
        self.assertEqual(queue_path(), Path(os.environ["BOOK2SPEECH_DATA"]) / "queue.json")
        save_queue([item("Egy")])
        self.assertEqual([i.title for i in load_queue()], ["Egy"])


if __name__ == "__main__":
    unittest.main()
