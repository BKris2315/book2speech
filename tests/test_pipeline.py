import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from src.formats import load_book
from src.pipeline import convert_book_stream, forget_outputs

FFMPEG = bool(shutil.which("ffmpeg"))
BOOK = "Első fejezet\nHó esik.\nII. fejezet\nFúj a szél odakint.\n3. fejezet\nCsend lett."


class Narration:
    """An engine that returns 0.1 s per segment and records what it read."""

    def __init__(self):
        self.read = []
        self.factory = Mock(side_effect=lambda *args, **kwargs: self)

    def synthesize(self, text):
        self.read.append(text)
        return np.full(2400, 0.1), 24000


class BookCase(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root / "Szél.txt"
        self.book.write_text(BOOK, encoding="utf-8")
        self.out = self.root / "out"
        self.chapters = load_book(self.book).chapters

    def run_book(self, engine=None, stop=None, **options):
        """All events, or those up to and including the first event of type stop."""
        engine = engine or Narration()
        options = dict(dict(engine_factory=engine.factory), **options)
        events = []
        stream = convert_book_stream(self.book, self.out, "kokoro", "", **options)
        for event in stream:
            events.append(event)
            if event["type"] == stop:
                stream.close()
                break
        return events


class PipelineTests(BookCase):
    def test_layouts(self):
        for layout in ("chapters", "book", "both"):
            with self.subTest(layout):
                shutil.rmtree(self.out, ignore_errors=True)
                events = self.run_book(layout=layout, chapter_gap=0.5)
                folder = Path(events[0]["output_dir"])
                manifest = json.loads((folder / "manifest.json").read_text())
                files = [e["file"] for e in events if e["type"] == "chapter_done"]
                kinds = [e["type"] for e in events]
                self.assertEqual(manifest["layout"], layout)
                if layout == "book":
                    self.assertEqual(files, [None] * 3)
                else:
                    self.assertEqual(len(files), 3)
                    self.assertTrue(all((folder / name).is_file() for name in files))
                if layout == "chapters":
                    self.assertNotIn("book_start", kinds)
                    self.assertNotIn("book_file", manifest)
                else:
                    done = events[kinds.index("book_done")]
                    self.assertLess(kinds.index("book_start"), kinds.index("book_done"))
                    self.assertEqual(done["file"], manifest["book_file"])
                    self.assertEqual(done["seconds"], 1.3)  # Three 0.1 s chapters and two 0.5 s gaps.
                    with wave.open(str(folder / done["file"])) as stream:
                        self.assertEqual(stream.getnframes(), 31200)
                self.assertFalse((folder / ".parts").exists())
                self.assertEqual(sorted(p.name for p in folder.iterdir()),
                                 sorted([n for n in files if n] + [manifest.get("book_file")] * (layout != "chapters")
                                        + ["manifest.json"]))

    def test_plain_wav_needs_no_ffmpeg(self):
        # needs_ffmpeg("wav", False) is False, and encode() says "Plain WAV works without it."
        for layout in ("chapters", "book"):
            with self.subTest(layout), patch("shutil.which", return_value=None):
                shutil.rmtree(self.out, ignore_errors=True)
                self.assertEqual(self.run_book(layout=layout)[-1]["type"], "complete")

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_m4b_is_always_one_book(self):
        events = self.run_book(output_format="m4b", layout="chapters")
        folder = Path(events[0]["output_dir"])
        self.assertEqual([e["file"] for e in events if e["type"] == "chapter_done"], [None] * 3)
        self.assertEqual(json.loads((folder / "manifest.json").read_text())["layout"], "book")
        self.assertEqual([p.suffix for p in folder.iterdir() if p.name != "manifest.json"], [".m4b"])

    def test_start_counts_characters_to_render(self):
        start = self.run_book(stop="start")[0]
        self.assertEqual(start["total_chars"], sum(len(ch.text) for ch in self.chapters))
        self.assertEqual(start["cached_chapters"], 0)

    def test_resume_reuses_finished_chapters(self):
        first = Narration()
        events = self.run_book(first, stop="chapter_done", runs=True)
        folder = Path(events[0]["output_dir"])
        self.assertEqual(first.read, [self.chapters[0].text])
        self.assertTrue((folder / ".parts").is_dir())

        second = Narration()
        events = self.run_book(second, runs=True)
        self.assertEqual(events[0]["output_dir"], str(folder))
        self.assertEqual(events[0]["cached_chapters"], 1)
        self.assertEqual(events[0]["total_chars"], sum(len(ch.text) for ch in self.chapters[1:]))
        self.assertEqual(second.read, [ch.text for ch in self.chapters[1:]])
        self.assertEqual([e["reused"] for e in events if e["type"] == "chapter_done"], [True, False, False])
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual([c["reused"] for c in manifest["chapters"]], [True, False, False])
        self.assertFalse((folder / ".parts").exists())

    def test_fully_rendered_book_resumes_without_a_model(self):
        self.run_book(stop="book_start", layout="book", runs=True)
        again = Narration()
        events = self.run_book(again, layout="book", runs=True)
        again.factory.assert_not_called()
        self.assertEqual(events[0]["cached_chapters"], 3)
        self.assertEqual(events[0]["total_chars"], 0)
        self.assertEqual(events[-1]["type"], "complete")

    def test_other_voice_starts_a_new_run(self):
        first = Path(self.run_book(stop="chapter_done", runs=True)[0]["output_dir"])
        other = Narration()
        events = self.run_book(other, runs=True, speed=1.1)
        self.assertNotEqual(Path(events[0]["output_dir"]), first)
        self.assertEqual(first.parent, Path(events[0]["output_dir"]).parent)
        self.assertEqual(events[0]["cached_chapters"], 0)
        self.assertEqual(len(other.read), 3)
        self.assertTrue((first / ".parts").is_dir())  # The other voice's unfinished run is left alone.

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_new_format_replaces_old_files(self):
        events = self.run_book()
        folder = Path(events[0]["output_dir"])
        old = sorted(p.name for p in folder.glob("*.wav"))
        self.assertEqual(len(old), 3)
        events = self.run_book(output_format="flac")
        self.assertEqual(Path(events[0]["output_dir"]), folder)
        self.assertEqual(list(folder.glob("*.wav")), [])
        self.assertEqual(len(list(folder.glob("*.flac"))), 3)

    def test_forget_outputs_only_touches_plain_names(self):
        folder = self.root / "run"
        folder.mkdir()
        outside = self.root / "keep.wav"
        for path in (folder / "001_a.wav", folder / "book.m4b", folder / "unlisted.wav", outside):
            path.write_bytes(b"x")
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({"chapters": [{"file": "001_a.wav"}, {"file": None}, {"file": "../keep.wav"}],
                                        "book_file": "book.m4b"}))
        forget_outputs(folder, manifest)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["manifest.json", "unlisted.wav"])
        self.assertTrue(outside.exists())
        forget_outputs(folder, folder / "missing.json")  # No manifest: nothing to do.


if __name__ == "__main__":
    unittest.main()


STORY = "Első fejezet\nHó esik. Fúj a szél.\nII. fejezet\nCsend lett. Ég a tűz.\n3. fejezet\nSüt a nap."
CUE = re.compile(r"(\d\d):(\d\d):(\d\d)[,.](\d\d\d) --> (\d\d):(\d\d):(\d\d)[,.](\d\d\d)\n(.+?)(?:\n\n|\Z)", re.S)


def cues(path):
    """(start_ms, end_ms, text) of every cue in an SRT or VTT file."""
    found = []
    for m in CUE.finditer(path.read_text(encoding="utf-8")):
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups()[:8])
        found.append(((h1 * 60 + m1) * 60000 + s1 * 1000 + ms1, (h2 * 60 + m2) * 60000 + s2 * 1000 + ms2,
                      " ".join(m.group(9).split())))
    return found


class Speaker(Narration):
    """Says each sentence as 0.08 s of tone per character, with 0.5 s of silence between sentences."""

    def synthesize(self, text):
        self.read.append(text)
        audio = []
        for n, sentence in enumerate(re.split(r"(?<=\.)\s+", text)):
            if n:
                audio.append(np.zeros(12000))
            t = np.arange(round(len(sentence) * 0.08 * 24000)) / 24000
            audio.append(0.5 * np.sin(2 * np.pi * 220 * t))
        return np.concatenate(audio), 24000


class SubtitlePipelineTests(BookCase):
    # Chapter 1: "Hó esik." 0.64 s, pause 0.5 s, "Fúj a szél." 0.88 s: 2.02 s, edge at the pause middle, 0.89 s.
    CHAPTER_ONE = [(0, 890, "Hó esik."), (890, 2020, "Fúj a szél.")]

    def setUp(self):
        super().setUp()
        self.book.write_text(STORY, encoding="utf-8")
        self.chapters = load_book(self.book).chapters

    def run_book(self, engine=None, stop=None, **options):
        return super().run_book(engine or Speaker(), stop, **options)

    def test_layouts_with_subtitles(self):
        for layout, fmt in [("chapters", "srt"), ("book", "vtt"), ("both", "srt")]:
            with self.subTest(layout):
                shutil.rmtree(self.out, ignore_errors=True)
                events = self.run_book(layout=layout, subtitles="sentence", subtitle_format=fmt, chapter_gap=2.0)
                folder = Path(events[0]["output_dir"])
                manifest = json.loads((folder / "manifest.json").read_text())
                self.assertEqual(manifest["subtitles"], fmt)
                done = [e for e in events if e["type"] == "chapter_done"]
                if layout == "book":
                    self.assertEqual([e["subtitle_file"] for e in done], [None] * 3)
                else:
                    for event, chapter in zip(done, manifest["chapters"]):
                        self.assertEqual(event["subtitle_file"], Path(event["file"]).stem + "." + fmt)
                        self.assertEqual(chapter["subtitle_file"], event["subtitle_file"])
                        found = cues(folder / event["subtitle_file"])
                        self.assertEqual(found[0][0], 0)
                        self.assertLessEqual(found[-1][1], chapter["seconds"] * 1000 + 0.5)
                        self.assertTrue(all(a < b for a, b, _ in found))
                    self.assertEqual(cues(folder / done[0]["subtitle_file"]), self.CHAPTER_ONE)
                if layout == "chapters":
                    self.assertNotIn("book_subtitle_file", manifest)
                else:
                    self.assertEqual(manifest["book_subtitle_file"], Path(manifest["book_file"]).stem + "." + fmt)
                    found = cues(folder / manifest["book_subtitle_file"])
                    self.assertEqual([t for *_, t in found],
                                     ["Hó esik.", "Fúj a szél.", "Csend lett.", "Ég a tűz.", "Süt a nap."])
                    self.assertEqual(found[:2], self.CHAPTER_ONE)
                    self.assertEqual(found[2][0], 2020 + 2000)  # After chapter one and the gap.
                    two = manifest["chapters"][1]["seconds"] * 1000
                    self.assertEqual(found[4][0], round(2020 + 2000 + two + 2000))
                    with wave.open(str(folder / manifest["book_file"])) as stream:
                        self.assertLessEqual(found[-1][1], stream.getnframes() / stream.getframerate() * 1000 + 0.5)

    def test_phrase_mode(self):
        self.book.write_text("Első fejezet\nHó esik, fúj a szél.\nII. fejezet\nCsend.\n3. fejezet\nNap.", encoding="utf-8")
        events = self.run_book(subtitles="phrase")
        first = Path(events[0]["output_dir"]) / [e for e in events if e["type"] == "chapter_done"][0]["subtitle_file"]
        self.assertEqual([t for *_, t in cues(first)], ["Hó esik,", "fúj a szél."])

    def test_off_writes_no_subtitles(self):
        events = self.run_book(layout="both")
        folder = Path(events[0]["output_dir"])
        self.assertEqual([p for p in folder.iterdir() if p.suffix in (".srt", ".vtt")], [])
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertIsNone(manifest["subtitles"])
        self.assertNotIn("book_subtitle_file", manifest)
        self.assertEqual({e.get("subtitle_file") for e in events if e["type"] == "chapter_done"}, {None})

    def test_invalid_choices(self):
        for options in [dict(subtitles="words"), dict(subtitles="sentence", subtitle_format="ass")]:
            with self.subTest(options), self.assertRaises(ValueError):
                self.run_book(**options)
        self.assertFalse(self.out.exists())

    def test_resume_with_subtitles_covers_reused_chapters(self):
        self.run_book(stop="chapter_done", runs=True)  # Subtitles off, interrupted after chapter one.
        again = Speaker()
        events = self.run_book(again, runs=True, subtitles="sentence")
        self.assertEqual(again.read, [ch.text for ch in self.chapters[1:]])
        done = [e for e in events if e["type"] == "chapter_done"]
        self.assertTrue(done[0]["reused"])
        self.assertEqual(cues(Path(events[0]["output_dir"]) / done[0]["subtitle_file"]), self.CHAPTER_ONE)

    def test_parts_without_timing_get_no_subtitles(self):
        for layout in ("chapters", "both"):
            with self.subTest(layout):
                shutil.rmtree(self.out, ignore_errors=True)
                first = self.run_book(stop="chapter_done", runs=True, layout=layout)
                for timing in (Path(first[0]["output_dir"]) / ".parts").glob("*.json"):
                    if timing.name != "voice.json":
                        timing.unlink()  # As if rendered by a version that kept no timing.
                events = self.run_book(runs=True, layout=layout, subtitles="sentence")
                self.assertEqual(events[-1]["type"], "complete")
                manifest = json.loads((Path(events[0]["output_dir"]) / "manifest.json").read_text())
                self.assertEqual([c["subtitle_file"] is not None for c in manifest["chapters"]], [False, True, True])
                if layout == "both":
                    found = cues(Path(events[0]["output_dir"]) / manifest["book_subtitle_file"])
                    self.assertEqual([t for *_, t in found], ["Csend lett.", "Ég a tűz.", "Süt a nap."])

    def test_new_run_removes_old_subtitles(self):
        events = self.run_book(layout="both", subtitles="sentence")
        folder = Path(events[0]["output_dir"])
        self.assertEqual(len(list(folder.glob("*.srt"))), 4)
        self.run_book(layout="both")
        self.assertEqual(list(folder.glob("*.srt")), [])


class EditedBookTests(BookCase):
    """The studio narrates an edited copy with the original's title tag, as render_options passes it."""

    def render(self, book, engine, stop=None, **options):
        events = []
        stream = convert_book_stream(book, self.out, "kokoro", "", engine_factory=engine.factory, runs=True,
                                     layout="book", tags={"title": "Szél"}, **options)
        for event in stream:
            events.append(event)
            if event["type"] == stop:
                stream.close()
                break
        return events

    def test_edit_to_one_chapter_reuses_the_others(self):
        from src.textedit import save_edited

        first = self.render(self.book, Narration(), stop="book_start")  # Every chapter narrated, not packaged.
        chapters = [[c.title, c.text] for c in self.chapters]
        chapters[1][1] = "Fúj a hideg szél odakint."
        edited = save_edited(self.book, chapters)

        again = Narration()
        events = self.render(edited, again)
        self.assertEqual(events[0]["output_dir"], first[0]["output_dir"])
        self.assertEqual(events[0]["cached_chapters"], 2)
        self.assertEqual(again.read, ["Fúj a hideg szél odakint."])
        self.assertEqual([e["reused"] for e in events if e["type"] == "chapter_done"], [True, False, True])

    def test_second_edit_resumes_the_first(self):
        from src.textedit import save_edited

        chapters = [[c.title, c.text] for c in self.chapters]
        chapters[0][1] = "Hó esik, sűrűn."
        once = save_edited(self.book, chapters)
        first = self.render(once, Narration(), stop="book_start")
        chapters[2][1] = "Csend lett, végre."
        twice = save_edited(self.book, chapters)
        again = Narration()
        events = self.render(twice, again)
        self.assertEqual(events[0]["output_dir"], first[0]["output_dir"])
        self.assertEqual(again.read, ["Csend lett, végre."])
