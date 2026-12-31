import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage, QTextCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton

from src import catalog
from src.batch import BOOK_OPTIONS, QueueItem, load_queue
from src.desktop import STATIC, Studio, get_value
from src.export import FORMATS
from src.narrator import Narrator
from src.textedit import join_hyphens, join_lines
from src.voices import app_data, library, list_voices


class InlineWorker:
    """Runs worker jobs in the calling thread, so patches on the narrator's engine apply."""

    def __init__(self):
        self.narrator = Narrator()

    def run(self, engine, work, *args):
        yield from work(self.narrator, *args)

    def kill(self):
        pass

    def stop(self):
        pass


def png():
    image = QImage(16, 16, QImage.Format.Format_RGB32)
    image.fill(QColor("darkred"))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data)


def epub_book(path, cover):
    from ebooklib import epub

    doc = epub.EpubBook()
    doc.set_identifier("wheel")
    doc.set_title("Az Idő Kereke")
    doc.set_language("hu")
    doc.add_author("Robert Jordan")
    chapters = []
    for number, text in enumerate(["Forog az Idő Kereke.", "Szél kerekedett."], 1):
        chapter = epub.EpubHtml(title=f"{number}. fejezet", file_name=f"c{number}.xhtml")
        chapter.content = f"<h1>{number}. fejezet</h1><p>{text}</p>"
        doc.add_item(chapter)
        chapters.append(chapter)
    doc.set_cover("cover.png", cover)
    doc.spine = chapters
    doc.add_item(epub.EpubNcx())
    doc.add_item(epub.EpubNav())
    epub.write_epub(str(path), doc)
    return path


def stall(narrator, marker, seconds):
    """Stands in for a model call that cannot be interrupted. Runs in the worker process."""
    Path(marker).touch()
    time.sleep(seconds)
    yield dict(type="error", message="The job was not stopped.")


class StudioCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")

    def setUp(self):
        self.studio = self.new_studio()

    def new_studio(self):
        with patch("src.desktop.studio_engine", return_value="omnivoice"):
            studio = Studio()
        studio.show()
        self.addCleanup(studio.close)
        self.app.processEvents()
        return studio

    def values(self, studio):
        return {key: get_value(widget) for key, widget in studio.remembered().items()}

    def choose(self, combo, data):
        index = combo.findData(data)
        self.assertGreaterEqual(index, 0, data)
        combo.setCurrentIndex(index)

    def wait(self):
        for _ in range(500):
            QTest.qWait(10)
            if self.studio.task is None:
                return
        self.fail("Background job did not finish")


class DesktopTests(StudioCase):
    def test_theme_and_layout(self):
        window = self.studio
        before = window.theme
        with patch.object(window, "settings") as settings:
            window.theme_button.click()
            self.assertNotEqual(window.theme, before)
            settings.setValue.assert_called_once_with("theme", window.theme)
        window.resize(740, 670)
        self.app.processEvents()
        self.assertEqual(window.columns.direction().name, "TopToBottom")
        self.assertFalse(window.player_bar.isVisible())
        self.assertTrue(window.empty.isVisible())

    def test_settings_stay_in_a_temporary_folder(self):
        settings = Path(self.studio.settings.fileName()).resolve()
        self.assertTrue(settings.is_relative_to(Path(tempfile.gettempdir()).resolve()), settings)
        self.assertTrue(library().resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()))

    def test_settings_round_trip_and_reset(self):
        window = self.studio
        factory = self.values(window)
        window.engine.setCurrentText("Kokoro")
        self.choose(window.format, "mp3")
        self.choose(window.quality, 160)
        self.choose(window.files, "both")
        window.gap.setValue(3.5)
        window.master.setChecked(not window.master.isChecked())
        window.chunk.setValue(600)
        window.flexible.setChecked(False)
        window.speed.setValue(0.9)
        window.code.setText("b")
        window.narrator_name.setText("Kata")
        window.output.setText("/tmp/könyvek")
        changed = self.values(window)
        self.assertNotEqual(changed, factory)
        window.close()

        again = self.new_studio()
        self.assertEqual(self.values(again), changed)
        again.reset_settings()
        self.assertEqual(self.values(again), factory)
        self.assertIsNone(again.settings.value("options/engine"))

    def test_quality_and_files_follow_format(self):
        window = self.studio
        for key, spec in FORMATS.items():
            with self.subTest(key):
                self.choose(window.format, key)
                offered = [window.quality.itemData(i) for i in range(window.quality.count())]
                self.assertEqual(offered, list(spec.bitrates))
                self.assertEqual(window.export_form.isRowVisible(window.quality), bool(spec.bitrates))
                if spec.bitrates:
                    self.assertEqual(window.quality.currentData(), spec.default)
                self.assertEqual(window.files.isEnabled(), not spec.book_only)
                if spec.book_only:
                    self.assertEqual(window.files.currentData(), "book")
        self.choose(window.format, "mp3")
        for layout, gap in [("chapters", False), ("book", True), ("both", True)]:
            self.choose(window.files, layout)
            self.assertEqual(window.export_form.isRowVisible(window.gap), gap)

    def test_new_format_starts_at_recommended_quality(self):
        window = self.studio
        self.choose(window.format, "mp3")
        self.choose(window.quality, 160)
        self.choose(window.files, "both")
        self.choose(window.files, "chapters")
        self.assertEqual(window.quality.currentData(), 160)
        self.choose(window.format, "opus")
        self.assertEqual(window.quality.currentData(), FORMATS["opus"].default)
        self.choose(window.format, "mp3")
        self.assertEqual(window.quality.currentData(), FORMATS["mp3"].default)
        # Rates both formats offer still reset: 64 kbps is not the same quality in MP3 and Opus.
        for source, rate, target in [("mp3", 64, "opus"), ("opus", 96, "mp3")]:
            self.assertIn(rate, FORMATS[target].bitrates)
            self.choose(window.format, source)
            self.choose(window.quality, rate)
            self.choose(window.format, target)
            self.assertEqual(window.quality.currentData(), FORMATS[target].default)
        self.choose(window.format, "mp3")
        self.choose(window.quality, 160)
        window.close()
        self.assertEqual(self.new_studio().quality.currentData(), 160)

    def test_subtitle_choices(self):
        window = self.studio
        self.assertIn("subtitles", window.remembered())
        self.assertIn("subtitle_format", window.remembered())
        self.choose(window.subtitles, "off")
        self.assertFalse(window.export_form.isRowVisible(window.subtitle_format))
        self.assertEqual(window.render_options()["subtitles"], "off")
        for mode in ("sentence", "phrase"):
            for fmt in ("srt", "vtt"):
                with self.subTest(mode=mode, fmt=fmt):
                    self.choose(window.subtitles, mode)
                    self.choose(window.subtitle_format, fmt)
                    self.assertTrue(window.export_form.isRowVisible(window.subtitle_format))
                    options = window.render_options()
                    self.assertEqual((options["subtitles"], options["subtitle_format"]), (mode, fmt))
        window.close()
        again = self.new_studio()
        self.assertEqual((again.subtitles.currentData(), again.subtitle_format.currentData()), ("phrase", "vtt"))
        self.assertTrue(again.export_form.isRowVisible(again.subtitle_format))

    def test_menus(self):
        window = self.studio
        menus = {menu.text().replace("&", ""): {a.text(): a for a in menu.menu().actions() if a.text()}
                 for menu in window.menuBar().actions()}
        self.assertEqual(list(menus), ["File", "Settings", "Help"])
        for title, starts in [("File", ["Open book", "Add books to queue", "Book queue", "Open output folder", "Quit"]),
                              ("Settings", ["Models and offline use", "Work offline", "Open voice library",
                                            "Reset settings"]),
                              ("Help", ["Guide", "Engines", "Voices", "Export", "About"])]:
            names = list(menus[title])
            self.assertEqual(len(names), len(starts), names)
            for name, start in zip(names, starts):
                self.assertTrue(name.startswith(start), name)
        helps = list(menus["Help"].values())
        self.assertEqual(helps[0].shortcut().toString(), "F1")
        self.assertTrue(list(menus["Settings"].values())[1].isCheckable())
        queue = list(menus["File"].values())[2]
        self.assertEqual(queue.shortcut().toString(), "Ctrl+L")
        queue.trigger()
        self.assertTrue(window.queue_dialog.isVisible())
        with patch.object(window, "show_guide") as show:
            for engine, anchor in [("Kokoro", "kokoro"), ("MOSS · HF", "hf"), ("OmniVoice", "omnivoice")]:
                window.engine.setCurrentText(engine)
                helps[1].trigger()
                show.assert_called_with(anchor)
            helps[2].trigger()
            show.assert_called_with("voices")
            helps[3].trigger()
            show.assert_called_with("export")
        with patch("src.desktop.QDesktopServices.openUrl") as open_url:
            list(menus["Settings"].values())[2].trigger()
        self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), library())
        self.assertTrue(library().is_dir())

    def test_guide_anchors(self):
        from src.desktop import ENGINES, GUIDE_ANCHORS, Guide

        names = set(re.findall(r'<a name="([^"]+)"', (STATIC / "guide.html").read_text(encoding="utf-8")))
        used = {"start", "voices", "export"} | {GUIDE_ANCHORS.get(key, key) for key in ENGINES.values()}
        self.assertLessEqual(used, names)
        positions = {}
        for anchor in ("start", "performance"):
            guide = Guide(self.studio, anchor)
            self.addCleanup(guide.close)
            guide.show()
            QTest.qWait(50)
            self.assertIn("Book2Speech", guide.browser.toPlainText())
            positions[anchor] = guide.browser.verticalScrollBar().value()
            margin = guide.browser.document().documentMargin()
        self.assertLessEqual(positions["start"], margin)  # "start" is the first element, inside the page margin.
        self.assertGreater(positions["performance"], 0)

    def test_book_fills_tags_and_cover(self):
        window = self.studio
        cover = png()
        with TemporaryDirectory() as tmp:
            window.read_book(epub_book(Path(tmp) / "wheel.epub", cover))
            self.wait()
        self.assertEqual(window.book_title.text(), "Az Idő Kereke")
        self.assertEqual(window.author.text(), "Robert Jordan")
        self.assertEqual(window.cover, cover)
        window.set_cover(b"not an image")
        self.assertEqual(window.cover, cover)
        self.assertEqual(window.status.objectName(), "error")
        window.set_cover(None)
        self.assertIsNone(window.cover)

    def test_save_and_use_a_voice(self):
        window = self.studio
        window.worker = InlineWorker()
        engine = Mock()
        engine.synthesize.return_value = (np.zeros(2400), 24000)
        engine.voice_sample = (np.full(2400, 0.2), 24000, "Jó estét.")
        with patch("src.narrator.create_engine", return_value=engine), \
                patch("src.desktop.QInputDialog.getText", return_value=("Mesélő", True)), \
                patch("src.desktop.QMessageBox.question") as question:
            self.assertFalse(window.save_voice_button.isEnabled())
            window.preview_voice()
            self.wait()
            self.assertTrue(window.save_voice_button.isEnabled())
            window.save_voice_button.click()
            question.assert_not_called()
            self.assertEqual(list_voices(), ["Mesélő"])
            self.assertEqual(window.mode.currentIndex(), 2)
            self.assertEqual(window.saved.currentText(), "Mesélő")
            options = window.options()
            self.assertEqual((options["reference_path"], options["ref_text"], options["style_prompt"]),
                             (library() / "Mesélő.wav", "Jó estét.", ""))

            engine.voice_sample = (np.full(2400, 0.2), 24000, "Más szöveg.")
            for answer, transcript in [(QMessageBox.StandardButton.No, "Jó estét."),
                                       (QMessageBox.StandardButton.Yes, "Más szöveg.")]:
                question.return_value = answer
                window.preview_voice()
                self.wait()
                window.save_voice_button.click()
                self.assertEqual((library() / "Mesélő.txt").read_text(encoding="utf-8"), transcript)
            self.assertEqual(question.call_count, 2)

            question.return_value = QMessageBox.StandardButton.Yes
            window.remove_voice()
            self.assertEqual(list_voices(), [])
            self.assertEqual(window.saved.count(), 0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "tagged WAV output goes through ffmpeg")
    def test_render_one_book_file(self):
        window = self.studio
        window.worker = InlineWorker()
        engine = Mock()
        engine.synthesize.return_value = (np.full(2400, 0.1), 24000)
        with TemporaryDirectory() as tmp, patch("src.narrator.create_engine", return_value=engine):
            path = Path(tmp) / "story.txt"
            path.write_text("Első fejezet\nHó esik.\nII. fejezet\nFúj a szél.", encoding="utf-8")
            window.output.setText(tmp)
            window.read_book(path)
            self.wait()
            self.choose(window.format, "wav")
            self.choose(window.files, "book")
            window.generate.click()
            self.wait()
            self.assertIn("Saved 2 chapter(s)", window.status.text())
            manifest = json.loads((window.folder / "manifest.json").read_text())
            self.assertEqual(window.tracks.count(), 1)
            self.assertTrue(window.tracks.itemText(0).startswith("Audiobook"))
            self.assertEqual(Path(window.tracks.itemData(0)), window.folder / manifest["book_file"])
            self.assertTrue((window.folder / manifest["book_file"]).is_file())
            self.assertEqual([c["file"] for c in manifest["chapters"]], [None, None])
            window.player.stop()

    def test_engines(self):
        window = self.studio
        self.assertEqual(window.options()["language"], "hu")
        window.engine.setCurrentText("Kokoro")
        self.assertEqual(window.options()["voice"], "af_heart")
        self.assertEqual(window.options()["language"], "en")
        self.assertTrue(window.language.isHidden())
        self.assertFalse(window.voice.isHidden())
        window.engine.setCurrentText("OmniVoice")
        self.assertIn("város", window.sample.toPlainText())

    def test_clone_mode(self):
        window = self.studio
        window.mode.setCurrentIndex(1)
        self.assertTrue(window.design.isHidden())
        self.assertTrue(window.transcript.isVisible())
        self.assertEqual(window.options()["style_prompt"], "")
        window.preview_voice()
        self.wait()
        self.assertIn("Choose a voice sample", window.status.text())
        window.engine.setCurrentText("Kokoro")
        self.assertTrue(window.pick_sample.isHidden())
        self.assertNotIn("reference_path", window.options())

    def test_zonos_voice_sources(self):
        window = self.studio
        window.engine.setCurrentText("ZONOS")
        window.mode.setCurrentIndex(0)
        self.assertEqual(window.mode.itemText(0), "Built-in voice")
        self.assertFalse(window.voice.isHidden())
        for field in (window.design, window.steps, window.saved_panel):
            self.assertTrue(field.isHidden())
        options = window.options()
        self.assertEqual((options["engine_name"], options["voice"], options["style_prompt"]), ("zonos", "Rupert", ""))
        self.assertNotIn("reference_path", options)
        window.mode.setCurrentIndex(1)
        self.assertTrue(window.voice.isHidden())
        self.assertFalse(window.pick_sample.isHidden())
        self.assertIn("reference_path", window.options())
        self.assertFalse(window.controls.isHidden())
        window.controls.setText("raspy=3")
        self.assertEqual(window.options()["style_prompt"], "raspy=3")
        window.engine.setCurrentText("OmniVoice")
        self.assertTrue(window.controls.isHidden())
        self.assertEqual(window.options()["style_prompt"], "")
        self.assertEqual(window.mode.itemText(0), "Design a voice")
        self.assertTrue(window.voice.isHidden())
        window.engine.setCurrentText("Supertonic")
        self.assertFalse(window.voice.isHidden())
        self.assertTrue(window.mode.isHidden())
        self.assertNotIn("reference_path", window.options())

    def test_book_preview_render(self):
        window = self.studio
        engine = Mock()
        engine.synthesize.return_value = (np.zeros(2400), 24000)
        window.worker = InlineWorker()
        with TemporaryDirectory() as tmp, patch("src.narrator.create_engine", return_value=engine) as create:
            path = Path(tmp) / "story.txt"
            path.write_text("Első fejezet\nHó esik.\nII. fejezet\nFúj a szél.", encoding="utf-8")
            window.output.setText(tmp)
            window.read_book(path)
            self.wait()
            self.assertEqual(window.selected(), ["1", "2"])
            window.select(False)
            self.assertFalse(window.generate.isEnabled())
            window.select(True)
            window.preview_voice()
            self.wait()
            self.assertTrue(Path(window.tracks.currentData()).exists())
            window.generate.click()
            self.wait()
            self.assertEqual(window.tracks.count(), 3, window.status.text())
            self.assertEqual(len(list(window.folder.glob("*.wav"))), 2)
            self.assertTrue((window.folder / "manifest.json").exists())
            self.assertEqual(window.progress.value(), 1000)
            create.assert_called_once()
            window.player.stop()

    def test_page_controls(self):
        window = self.studio
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.txt"
            path.write_text("a" * 1800 + "b" * 1800 + "c" * 30)
            window.read_book(path)
            self.wait()
            self.assertEqual(window.last_page.value(), 3)
            window.first_page.setValue(2)
            self.assertFalse(window.generate.isEnabled())
            window.apply.click()
            self.wait()
            self.assertEqual(window.applied_pages, "2-3")
            window.intervals.setChecked(True)
            window.pages.setText("1,3")
            window.apply.click()
            self.wait()
            self.assertEqual(window.selected(), ["1", "2"])
            window.reset_pages()
            self.wait()
            self.assertEqual(window.applied_pages, "")
            self.assertEqual(window.selected(), ["1"])

    def test_cancel(self):
        window = self.studio
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.txt"
            path.write_text("Text")
            window.read_book(path)
            window.cancel()
            self.wait()
            self.assertTrue(window.controls.isEnabled())
            self.assertFalse(window.stop.isVisible())

    def test_cancel_kills_blocked_worker_job(self):
        window = self.studio
        with TemporaryDirectory() as tmp:
            marker = Path(tmp) / "started"
            window.start("Working…", window.worker.run, "omnivoice", stall, str(marker), 60)
            for _ in range(3000):
                if marker.exists():
                    break
                QTest.qWait(10)
            self.assertTrue(marker.exists(), "The worker job did not start")
            begin = time.monotonic()
            window.cancel()
            self.wait()
            self.assertLess(time.monotonic() - begin, 10)
            self.assertIn("Stopped", window.status.text())
            self.assertTrue(window.controls.isEnabled())
            self.assertFalse(window.stop.isVisible())


class Reader:
    """A fake engine. Fails on text with HIBA. Holds once on text with MEGÁLL until released."""

    def __init__(self):
        self.read = []
        self.reached, self.release = threading.Event(), threading.Event()
        self.held = False

    def synthesize(self, text):
        if "MEGÁLL" in text and not self.held:
            self.held = True
            self.reached.set()
            self.release.wait(10)
        self.read.append(text)
        if "HIBA" in text:
            raise RuntimeError("Az olvasó elakadt.")
        return np.full(2400, 0.1), 24000


class LateStopWorker(InlineWorker):
    """Like the real worker after its last event: Stop kills it before the end marker arrives."""

    def __init__(self):
        super().__init__()
        self.killed = threading.Event()

    def run(self, engine, work, *args):
        yield from work(self.narrator, *args)
        self.killed.wait(10)
        raise RuntimeError("The narrator process ended unexpectedly.")

    def kill(self):
        self.killed.set()


class QueueTests(StudioCase):
    def setUp(self):
        super().setUp()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.studio.output.setText(str(self.root / "out"))
        self.studio.worker = InlineWorker()
        self.reader = Reader()
        patcher = patch("src.narrator.create_engine", return_value=self.reader)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.reader.release.set)

    def write_book(self, name, *texts):
        path = self.root / f"{name}.txt"
        headings = ["Első fejezet", "II. fejezet", "3. fejezet"]
        path.write_text("\n".join(f"{h}\n{text}" for h, text in zip(headings, texts)), encoding="utf-8")
        return path

    def open_book(self, name, *texts):
        path = self.write_book(name, *texts)
        self.studio.read_book(path)
        self.wait()
        return path

    def wait_queue(self, seconds=10):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QTest.qWait(10)
            if not self.studio.queue_running and self.studio.task is None:
                QTest.qWait(20)
                return
        self.fail("The queue did not finish")

    def items(self, *titles):
        return [QueueItem(str(self.root / f"{t}.txt"), str(self.root / "out"), {"engine_name": "omnivoice"}, t)
                for t in titles]

    def test_add_to_queue_keeps_the_settings_of_that_moment(self):
        window = self.studio
        self.open_book("Szél", "Hó esik.", "Fúj a szél.")
        window.narrator_name.setText("Kata")
        window.add_to_queue()
        [item] = window.queue
        snapshot = json.loads(json.dumps(item.options, default=str))
        self.assertEqual(snapshot, json.loads(json.dumps(window.render_options(), default=str)))
        self.assertEqual(item.title, "Szél")
        self.assertEqual(window.queue_button.text(), "Queue · 1")
        window.engine.setCurrentText("Kokoro")
        self.choose(window.files, "both")
        window.narrator_name.setText("Más")
        window.chapters.item(1).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(json.loads(json.dumps(item.options, default=str)), snapshot)
        self.assertEqual(snapshot["chapter_spec"], "1,2")
        self.assertEqual(snapshot["tags"]["narrator"], "Kata")

    def test_add_files_takes_every_chapter_and_the_books_own_tags(self):
        window = self.studio
        self.open_book("Szél", "Hó esik.", "Fúj a szél.")
        window.chapters.item(0).setCheckState(Qt.CheckState.Unchecked)
        window.narrator_name.setText("Kata")
        paths = [self.write_book("első_könyv", "A."), self.write_book("második", "B.")]
        window.add_files_to_queue(paths)
        self.assertEqual([i.title for i in window.queue], ["első könyv", "második"])
        self.assertEqual([i.book for i in window.queue], [str(p) for p in paths])
        for item in window.queue:
            self.assertEqual((item.options["chapter_spec"], item.options["pdf_pages"], item.options["cover"]), ("", "", None))
            self.assertEqual(item.options["tags"], {"narrator": "Kata"})
        self.assertTrue(window.queue_dialog.isVisible())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FLAC needs ffmpeg")
    def test_runs_every_book_in_order(self):
        window = self.studio
        self.open_book("Egy", "Hó esik.", "Fúj a szél.")
        self.choose(window.format, "wav")
        self.choose(window.files, "chapters")
        window.add_to_queue()
        self.open_book("Kettő", "Eső esik.", "Süt a nap.")
        self.choose(window.format, "flac")
        self.choose(window.files, "book")
        window.add_to_queue()
        window.toggle_queue()
        self.wait_queue()
        first, second = window.queue
        self.assertEqual([first.status, second.status], ["done", "done"])
        self.assertEqual(self.reader.read, ["Hó esik.", "Fúj a szél.", "Eső esik.", "Süt a nap."])
        self.assertEqual(len(list(Path(first.folder).glob("*.wav"))), 2)
        self.assertEqual([p.suffix for p in Path(second.folder).iterdir() if p.name != "manifest.json"], [".flac"])
        self.assertIn("Queue finished: 2 book(s) done.", window.status.text())
        self.assertEqual(window.queue_button.text(), "Queue")
        self.assertEqual([i.status for i in load_queue()], ["done", "done"])

    def test_failed_book_does_not_stop_the_queue(self):
        window = self.studio
        self.open_book("Rossz", "HIBA van itt.")
        window.add_to_queue()
        self.open_book("Jó", "Minden rendben.")
        window.add_to_queue()
        window.toggle_queue()
        self.wait_queue()
        bad, good = window.queue
        self.assertEqual((bad.status, good.status), ("failed", "done"))
        self.assertIn("Az olvasó elakadt.", bad.message)
        self.assertIn("Queue finished: 1 book(s) done, 1 failed.", window.status.text())
        self.assertEqual(window.status.objectName(), "error")

    def test_stop_pauses_and_start_resumes(self):
        window = self.studio
        self.open_book("Hosszú", "Hó esik.", "MEGÁLL a szél.", "Csend lett.")
        window.add_to_queue()
        window.toggle_queue()
        self.assertTrue(self.reader.reached.wait(10))
        window.toggle_queue()  # Stop.
        self.reader.release.set()
        self.wait_queue()
        [item] = window.queue
        self.assertEqual(item.status, "stopped")
        self.assertFalse(window.queue_running)
        folder = item.folder
        self.reader.read.clear()
        window.toggle_queue()
        self.wait_queue()
        self.assertEqual(item.status, "done")
        self.assertEqual(item.folder, folder)
        self.assertEqual(self.reader.read, ["MEGÁLL a szél.", "Csend lett."])
        manifest = json.loads((Path(folder) / "manifest.json").read_text())
        self.assertEqual([c["reused"] for c in manifest["chapters"]], [True, False, False])

    def test_late_stop_keeps_a_finished_book(self):
        window = self.studio
        window.worker = LateStopWorker()
        self.addCleanup(window.worker.killed.set)
        self.open_book("Kész", "Hó esik.")
        window.add_to_queue()
        window.toggle_queue()
        [item] = window.queue
        for _ in range(500):
            QTest.qWait(10)
            if item.status == "done":
                break
        self.assertEqual(item.status, "done")
        self.assertIsNotNone(window.task)
        window.toggle_queue()  # Stop, after the book finished but before its job ended.
        self.wait_queue()
        self.assertEqual(item.status, "done")
        self.assertIn("Queue finished: 1 book(s) done.", window.status.text())

    def test_queue_survives_a_restart(self):
        window = self.studio
        window.queue = self.items("Egy", "Kettő", "Három")
        window.queue[0].status = "running"
        window.queue[2].status = "done"
        window.queue_changed()
        window.queue = []  # Closing must not save over the file this test wrote.
        again = self.new_studio()
        self.assertEqual([i.title for i in again.queue], ["Egy", "Kettő", "Három"])
        self.assertEqual([i.status for i in again.queue], ["waiting", "waiting", "done"])
        self.assertIn("Interrupted", again.queue[0].message)
        self.assertEqual(again.queue_button.text(), "Queue · 2")

    def test_apply_settings_keeps_the_book_options(self):
        window = self.studio
        self.open_book("Mese", "Hó esik.", "Fúj a szél.", "Csend lett.")
        window.chapters.item(1).setCheckState(Qt.CheckState.Unchecked)
        window.book_title.setText("Saját cím")
        window.add_to_queue()
        [item] = window.queue
        item.status, item.message = "failed", "CUDA error"
        busy = self.items("Fut")[0]
        busy.status = "running"
        window.queue.append(busy)
        window.queue_item = busy
        book_options = {k: item.options[k] for k in BOOK_OPTIONS}
        window.engine.setCurrentText("Kokoro")
        self.choose(window.format, "wav")
        window.chunk.setValue(700)
        window.apply_settings_to([item.id, busy.id])
        self.assertEqual({k: item.options[k] for k in BOOK_OPTIONS}, book_options)
        self.assertEqual(item.options["chapter_spec"], "1,3")
        self.assertEqual(item.options["tags"]["title"], "Saját cím")
        self.assertEqual((item.options["engine_name"], item.options["max_chunk_chars"]), ("kokoro", 700))
        self.assertEqual((item.status, item.message), ("waiting", "New settings"))
        self.assertEqual((busy.status, busy.options), ("running", {"engine_name": "omnivoice"}))
        window.queue_item = None

    def test_move_with_a_multiple_selection(self):
        window = self.studio
        window.queue = self.items(*"abcd")
        ids = {item.title: item.id for item in window.queue}

        def move(titles, step):
            window.move_in_queue([ids[t] for t in titles], step)
            return "".join(i.title for i in window.queue)

        self.assertEqual(move("ab", -1), "abcd")  # Already at the top.
        self.assertEqual(move("ac", -1), "acbd")
        self.assertEqual(move("bd", 1), "acbd")  # d is at the bottom; b stays above it.
        self.assertEqual(move("ab", 1), "cadb")
        self.assertEqual(move("db", 1), "cadb")
        self.assertEqual(move("ca", 1), "dcab")
        self.assertEqual("".join(i.title for i in load_queue()), "dcab")

    def test_remove_and_clear_finished(self):
        window = self.studio
        window.queue = self.items("fut", "kész", "hibás", "vár")
        running, done, failed, waiting = window.queue
        running.status, done.status, failed.status = "running", "done", "failed"
        window.queue_item = running
        window.remove_from_queue([running.id, waiting.id])
        self.assertEqual(window.queue, [running, done, failed])
        window.clear_finished()
        self.assertEqual(window.queue, [running, failed])
        window.queue_item = None

    def test_dialog(self):
        window = self.studio
        window.queue = self.items("Egy", "Kettő", "Három")
        window.queue[2].status = "done"
        window.show_queue()
        dialog = window.queue_dialog
        rows = [dialog.list.item(i) for i in range(dialog.list.count())]
        self.assertEqual([r.data(Qt.ItemDataRole.UserRole) for r in rows], [i.id for i in window.queue])
        self.assertTrue(rows[0].text().startswith("Egy\n"))
        self.assertIn("Done", rows[2].text())
        self.assertIn(window.queue[0].summary(), rows[0].toolTip())
        self.assertEqual((dialog.start_button.text(), dialog.start_button.isEnabled()), ("Start queue", True))

        rows[1].setSelected(True)
        buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
        buttons["Move up"].click()
        self.assertEqual([i.title for i in window.queue], ["Kettő", "Egy", "Három"])
        self.assertEqual(dialog.selected(), [window.queue[0].id])

        for item in window.queue:
            item.status = "done"
        window.queue_changed()
        self.assertFalse(dialog.start_button.isEnabled())
        window.queue_running = True
        window.queue_changed()
        self.assertEqual((dialog.start_button.text(), dialog.start_button.isEnabled()), ("Stop queue", True))
        window.queue_running = False

    def test_start_refusals(self):
        window = self.studio
        window.toggle_queue()
        self.assertIn("No books are waiting", window.status.text())
        self.assertFalse(window.queue_running)
        window.queue = self.items("Egy")
        window.task = Mock()
        window.toggle_queue()
        self.assertIn("Wait for the current job", window.status.text())
        self.assertFalse(window.queue_running)
        window.task = None

    def test_drop_books(self):
        window = self.studio
        paths = [self.write_book("egyik", "A."), self.write_book("másik", "B.")]

        def mime(*files):
            data = QMimeData()
            data.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
            return data

        def enter(data):
            event = QDragEnterEvent(QPoint(5, 5), Qt.DropAction.CopyAction, data,
                                    Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            window.dragEnterEvent(event)
            return event.isAccepted()

        def drop(data):  # The event does not own its mime data: keep it alive while the event is used.
            window.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, data,
                                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

        both, mixed, single = mime(*paths), mime(paths[0], self.root / "program.exe"), mime(paths[1])
        self.assertTrue(enter(both))
        self.assertFalse(enter(mixed))
        drop(both)
        self.assertEqual([i.book for i in window.queue], [str(p) for p in paths])
        self.assertTrue(window.queue_dialog.isVisible())
        drop(single)
        self.wait()
        self.assertEqual(window.book, paths[1])
        self.assertEqual(len(window.queue), 2)


class EditorTests(StudioCase):
    def setUp(self):
        super().setUp()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cover = png()
        self.source = epub_book(self.root / "wheel.epub", self.cover)
        self.original = self.source.read_bytes()
        self.studio.output.setText(str(self.root / "out"))
        self.studio.read_book(self.source)
        self.wait()

    def editor(self):
        from src.desktop import TextEditor

        self.studio.edit_text()
        [editor] = [e for e in self.studio.findChildren(TextEditor) if e.isVisible()]
        return editor

    def place(self, editor, start, end=None):
        cursor = editor.text.textCursor()
        cursor.setPosition(start)
        if end is not None:
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        editor.text.setTextCursor(cursor)

    def test_opens_with_the_book_chapters(self):
        editor = self.editor()
        self.assertEqual(editor.chapters, [["1. fejezet", "Forog az Idő Kereke."], ["2. fejezet", "Szél kerekedett."]])
        self.assertEqual(editor.list.count(), 2)
        self.assertEqual(editor.text.toPlainText(), "Forog az Idő Kereke.")

    def test_fix_replace_and_undo(self):
        editor = self.editor()
        editor.chapters[1][1] = "Szél kere-\nkedett a\nKödhegységben."
        editor.refresh(0)
        editor.apply_fix("Join hyphenated words", join_hyphens)
        self.assertEqual(editor.chapters[1][1], "Szél kerekedett a\nKödhegységben.")
        self.assertEqual(editor.note.text(), "Join hyphenated words: 1 change(s).")
        editor.apply_fix("Join hyphenated words", join_hyphens)
        self.assertIn("0 change(s).", editor.note.text())
        editor.find.setText("szél")
        editor.replacement.setText("Vihar")
        editor.replace()
        self.assertEqual(editor.chapters[1][1], "Vihar kerekedett a\nKödhegységben.")
        self.assertEqual(editor.note.text(), "Replaced 1 time(s).")
        editor.undo()
        self.assertEqual(editor.chapters[1][1], "Szél kerekedett a\nKödhegységben.")
        editor.undo()
        editor.undo()
        self.assertEqual(editor.chapters[1][1], "Szél kere-\nkedett a\nKödhegységben.")
        editor.undo()
        self.assertEqual(editor.note.text(), "Nothing to undo.")

    def test_bad_regex(self):
        editor = self.editor()
        before = [list(c) for c in editor.chapters]
        for find, replacement in [("(", "x"), ("(Idő)", r"\2")]:
            with self.subTest(find=find, replacement=replacement):
                editor.find.setText(find)
                editor.replacement.setText(replacement)
                editor.regex.setChecked(True)
                editor.replace()
                self.assertTrue(editor.note.text().startswith("Cannot replace:"), editor.note.text())
                self.assertEqual(editor.chapters, before)
                self.assertEqual(editor.history, [])

    def test_typing_is_kept_between_chapters(self):
        editor = self.editor()
        editor.title.setText("Az első")
        editor.text.setPlainText("Átírt szöveg.")
        editor.list.setCurrentRow(1)
        self.assertEqual(editor.text.toPlainText(), "Szél kerekedett.")
        editor.list.setCurrentRow(0)
        self.assertEqual((editor.title.text(), editor.text.toPlainText()), ("Az első", "Átírt szöveg."))
        editor.apply_fix("Join broken lines", join_lines)
        self.assertEqual(editor.chapters[0], ["Az első", "Átírt szöveg."])

    def test_merge_split_delete(self):
        editor = self.editor()
        editor.list.setCurrentRow(1)
        editor.merge()
        self.assertIn("last chapter", editor.note.text())
        self.assertEqual((len(editor.chapters), editor.history), (2, []))
        editor.list.setCurrentRow(0)
        editor.merge()
        self.assertEqual(editor.chapters, [["1. fejezet", "Forog az Idő Kereke.\n\nSzél kerekedett."]])

        for position in (0, len(editor.text.toPlainText())):
            self.place(editor, position)
            editor.split()
            self.assertIn("Put the text cursor", editor.note.text())
            self.assertEqual(len(editor.chapters), 1)
        self.place(editor, len("Forog az Idő Kereke."))
        editor.split()
        self.assertEqual(editor.chapters, [["1. fejezet", "Forog az Idő Kereke."],
                                           ["1. fejezet (continued)", "Szél kerekedett."]])
        self.assertEqual(editor.list.currentRow(), 1)

        editor.delete()
        self.assertEqual(editor.chapters, [["1. fejezet", "Forog az Idő Kereke."]])
        editor.delete()
        self.assertIn("at least one chapter", editor.note.text())
        self.assertEqual(len(editor.chapters), 1)
        for _ in range(3):
            editor.undo()
        self.assertEqual(editor.chapters, [["1. fejezet", "Forog az Idő Kereke."], ["2. fejezet", "Szél kerekedett."]])

    def test_history_keeps_thirty_steps(self):
        editor = self.editor()
        for _ in range(35):
            editor.apply_fix("Join broken lines", join_lines)
        self.assertEqual(len(editor.history), 30)

    def test_to_preview(self):
        editor = self.editor()
        editor.to_preview()
        self.assertEqual(editor.note.text(), "Select some text first.")
        self.place(editor, 9, 20)
        editor.to_preview()
        self.assertEqual(self.studio.sample.toPlainText(), "Idő Kereke.")
        editor.text.setPlainText("Hosszú mondat. " * 50)
        self.place(editor, 0, len(editor.text.toPlainText()))
        editor.to_preview()
        self.assertEqual(self.studio.sample.toPlainText(), ("Hosszú mondat. " * 50).strip()[:500])
        self.assertIn("first 500 characters", editor.note.text())

    def save(self, editor):
        editor.save()
        self.wait()
        return self.studio.book

    def test_save_keeps_the_book_details(self):
        window = self.studio
        window.author.setText("Robert Jordan")
        editor = self.editor()
        editor.text.setPlainText("Forog az Idő Kereke, jönnek-mennek a korok.")
        edited = self.save(editor)
        self.assertNotEqual(edited, self.source)
        self.assertEqual(edited.parent, app_data() / "edited")
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(window.original_book, self.source)
        self.assertEqual(window.title.text(), "Az Idő Kereke  ·  edited")
        self.assertEqual((window.book_title.text(), window.author.text(), window.cover),
                         ("Az Idő Kereke", "Robert Jordan", self.cover))
        self.assertTrue(window.original_button.isVisible())

        window.reload()  # Applying pages reads the edited copy again.
        self.wait()
        self.assertEqual(window.title.text(), "Az Idő Kereke  ·  edited")
        self.assertEqual((window.book_title.text(), window.author.text(), window.cover),
                         ("Az Idő Kereke", "Robert Jordan", self.cover))

        again = self.editor()  # Editing the edited copy stays tied to the original book.
        self.assertEqual(again.chapters[0][1], "Forog az Idő Kereke, jönnek-mennek a korok.")
        again.text.setPlainText("Harmadik változat.")
        self.save(again)
        self.assertEqual(window.original_book, self.source)

        window.book_title.setText("Kézi cím")
        window.use_original()
        self.wait()
        self.assertEqual(window.book, self.source)
        self.assertIsNone(window.original_book)
        self.assertEqual((window.title.text(), window.book_title.text(), window.cover),
                         ("Az Idő Kereke", "Az Idő Kereke", self.cover))
        self.assertFalse(window.original_button.isVisible())

    def test_edited_copy_renders_and_queues(self):
        window = self.studio
        window.worker = InlineWorker()
        engine = Mock()
        engine.synthesize.return_value = (np.full(2400, 0.1), 24000)
        editor = self.editor()
        editor.text.setPlainText("Átírt első fejezet.")
        edited = self.save(editor)
        window.add_to_queue()
        [item] = window.queue
        self.assertEqual((item.book, item.title), (str(edited), "Az Idő Kereke"))
        self.choose(window.format, "wav")
        with patch("src.narrator.create_engine", return_value=engine):
            window.generate.click()
            self.wait()
        self.assertEqual([c.args[0] for c in engine.synthesize.call_args_list], ["Átírt első fejezet.", "Szél kerekedett."])
        self.assertIn("Saved 2 chapter(s)", window.status.text())
        manifest = json.loads((window.folder / "manifest.json").read_text())
        self.assertEqual((manifest["title"], manifest["source"]), ("Az Idő Kereke", edited.name))
        window.player.stop()


class ModelsTests(StudioCase):
    MODELS = {m.key: m for m in catalog.CATALOG}

    def setUp(self):
        super().setUp()
        self.stop = patch.object(self.studio.worker, "stop", wraps=self.studio.worker.stop).start()
        self.addCleanup(patch.stopall)
        patch("src.catalog.installed", side_effect=lambda package: package != "parler_tts").start()
        self.fill("omnivoice", {"x": 2_500_000_000}, [("main", ["config.json"])])
        kokoro = self.MODELS["kokoro"]
        self.fill("kokoro", {"a": 300_000_000}, [("main", ["config.json", kokoro.files[2]])])
        self.studio.show_models()
        self.dialog = self.studio.models_dialog

    def fill(self, key, blobs, snapshots):
        folder = catalog.repo_folder(self.MODELS[key].repo)
        (folder / "blobs").mkdir(parents=True)
        for name, size in blobs.items():
            with open(folder / "blobs" / name, "wb") as blob:
                blob.truncate(size)  # Sparse: the size counts, the disk stays empty.
        for revision, files in snapshots:
            for name in files:
                (folder / "snapshots" / revision / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / "snapshots" / revision / name).write_text("x")

    def row(self, key):
        state, get, drop = self.dialog.rows[key]
        return state.text(), get.text(), get.isEnabled(), drop.isEnabled()

    def test_states(self):
        self.assertTrue(self.dialog.isVisible())
        self.assertEqual(self.row("omnivoice"), ("Downloaded · 2.5 GB", "Download", False, True))
        self.assertEqual(self.row("kokoro"), ("Partly downloaded · 300 MB", "Continue", True, True))
        self.assertEqual(self.row("whisper"), ("Not downloaded  · optional", "Download", True, False))
        state, get, drop = self.dialog.rows["parler"]
        self.assertEqual(state.text(), 'Parler is not installed. Install it with: pip install "book2speech[parler]"')
        self.assertTrue(get.isHidden() and drop.isHidden())
        self.assertIn(str(catalog.hub_cache()), "\n".join(l.text() for l in self.dialog.findChildren(QLabel)))

    def test_whole_repo_stopped_between_files_can_continue(self):
        catalog.file_list(self.MODELS["omnivoice"].repo).write_text('["config.json", "model.safetensors"]',
                                                                     encoding="utf-8")
        self.dialog.refresh()
        self.assertEqual(self.row("omnivoice"), ("Partly downloaded · 2.5 GB", "Continue", True, True))

    def test_busy(self):
        self.studio.task = Mock()
        self.dialog.refresh()
        for key in ("omnivoice", "kokoro", "whisper"):
            self.assertEqual(self.row(key)[2:], (False, False), key)
        self.studio.task = None
        self.dialog.refresh()
        self.assertEqual(self.row("kokoro")[2:], (True, True))

    def test_offline(self):
        window = self.studio
        window.set_offline(True)
        self.assertTrue(catalog.offline())
        self.assertTrue(window.offline_action.isChecked() and self.dialog.offline.isChecked())
        self.assertIn(window.settings.value("offline"), (True, "true"))
        self.stop.assert_called_once()
        self.assertFalse(window.restart_worker)
        for key in ("kokoro", "whisper"):
            self.assertFalse(self.row(key)[2], key)
        self.assertIn("offline", self.dialog.rows["kokoro"][1].toolTip())
        window.download_model(self.MODELS["kokoro"])
        self.assertIsNone(window.task)
        self.assertEqual(window.status.text(), "Switch off offline work to download.")

        self.dialog.offline.setChecked(False)  # The dialog's own checkbox.
        self.assertFalse(catalog.offline())
        self.assertNotIn("TRANSFORMERS_OFFLINE", os.environ)
        self.assertFalse(window.offline_action.isChecked())
        self.assertTrue(self.row("kokoro")[2])
        window.offline_action.trigger()  # The menu item.
        self.assertTrue(catalog.offline() and self.dialog.offline.isChecked())

    def test_offline_is_remembered(self):
        self.studio.set_offline(True)
        self.studio.close()
        catalog.set_offline(False)
        again = self.new_studio()
        self.assertTrue(catalog.offline())
        self.assertTrue(again.offline_action.isChecked())
        again.set_offline(False)
        again.close()
        catalog.set_offline(True)
        third = self.new_studio()
        self.assertFalse(catalog.offline())
        self.assertFalse(third.offline_action.isChecked())

    def test_offline_change_while_busy_restarts_the_worker_later(self):
        window = self.studio
        window.task = Mock()
        window.set_offline(True)
        self.stop.assert_not_called()
        self.assertTrue(window.restart_worker)
        window.finished()
        self.stop.assert_called_once()
        self.assertFalse(window.restart_worker)

    def test_download(self):
        window = self.studio
        window.worker = InlineWorker()
        calls = []

        def fake(narrator, repo, files):
            calls.append((repo, files))
            yield dict(type="download", repo=repo, done=150_000_000, total=600_000_000)
            yield dict(type="download", repo=repo, done=600_000_000, total=600_000_000)
            yield dict(type="downloaded", repo=repo, total=600_000_000)

        kokoro = self.MODELS["kokoro"]
        with patch("src.desktop.download", fake):
            window.download_model(kokoro)
            self.assertEqual(self.row("kokoro")[2:], (False, False))  # Busy while it runs.
            self.wait()
        self.assertEqual(calls, [(kokoro.repo, kokoro.files)])
        self.assertEqual(window.status.text(), "Downloaded Kokoro and its voices. It now works offline.")
        self.assertEqual(self.row("kokoro")[2:], (True, True))

        window.download_name = "Kokoro and its voices"
        window.handle(dict(type="download", repo=kokoro.repo, done=150_000_000, total=1_200_000_000))
        self.assertEqual(window.progress.value(), 125)
        self.assertEqual(window.status.text(), "Downloading Kokoro and its voices   ·   150 MB of 1.2 GB")

    def test_delete(self):
        window = self.studio
        folder = catalog.repo_folder(self.MODELS["kokoro"].repo)
        with patch("src.desktop.QMessageBox.question", return_value=QMessageBox.StandardButton.No):
            window.delete_model(self.MODELS["kokoro"])
        self.assertTrue(folder.exists())
        self.stop.assert_not_called()
        with patch("src.desktop.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            window.delete_model(self.MODELS["kokoro"])
        self.assertFalse(folder.exists())
        self.stop.assert_called_once()
        self.assertEqual(self.row("kokoro"), ("Not downloaded", "Download", True, False))
        self.assertEqual(window.status.text(), "Deleted Kokoro and its voices.")

    def test_megabytes(self):
        from src.desktop import megabytes

        for size, text in [(0, "0 MB"), (82_000_000, "82 MB"), (1_000_000_000, "1.0 GB"), (2_540_000_000, "2.5 GB")]:
            self.assertEqual(megabytes(size), text)
