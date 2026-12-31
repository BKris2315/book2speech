"""Native Book2Speech studio. All model and document work runs off the UI thread."""
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
from tempfile import TemporaryDirectory
from uuid import uuid4

from PyQt6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence, QPixmap
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QApplication, QBoxLayout, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QAbstractItemView, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QTextBrowser, QVBoxLayout, QWidget,
)

from .batch import BOOK_OPTIONS, QueueItem, load_queue, save_queue
from .export import FORMATS
from .textedit import FIXES, replace_all, save_edited, tidy
from .formats import get_available_formats, load_book
from .omni import SAMPLES
from .tts_engines import CLONING, list_engine_voices, studio_engine
from .voices import delete_voice, library, list_voices, save_voice, voice_files
from .worker import Worker, download, preview, render
from . import catalog

STATIC = Path(__file__).with_name("static")
ENGINES = {"OmniVoice": "omnivoice", "Kokoro": "kokoro", "XTTS v2": "xtts",
           "ZONOS": "zonos", "Supertonic": "supertonic", "Parler": "parler", "MOSS · HF": "moss", "F5 · HF": "f5"}
MULTILINGUAL = {"omnivoice", "xtts", "zonos", "supertonic"}  # Engines that read the Language choice.
LANGUAGES = {"Hungarian": "hu", "English": "en", "German": "de", "Spanish": "es"}
GUIDE_ANCHORS = {"moss": "hf", "f5": "hf"}  # Guide sections; other engines use their own name.
FORMAT_NAMES = {"wav": "WAV · lossless, largest", "flac": "FLAC · lossless, half size",
                "mp3": "MP3 · plays everywhere", "opus": "Opus · smallest files",
                "m4b": "M4B · audiobook with chapters"}
FILES = {"One file per chapter": "chapters", "One audiobook file": "book", "Both": "both"}
SUBTITLES = {"Off": "off", "Sentences": "sentence", "Short phrases": "phrase"}


THEMES = {
    "light": dict(base="#dedbd1", surface="#f4f1e7", field="#fcfaf2", ink="#262720",
                  muted="#616155", edge="#b7b5a8", soft="#eae7db", dash="#8f8d7f",
                  accent="#ac3913", hover="#e1decf", error="#ab2a14"),
    "dark": dict(base="#191b19", surface="#292b28", field="#20221f", ink="#f5f0df",
                 muted="#bdbba9", edge="#505249", soft="#232521", dash="#77786a",
                 accent="#ff9062", hover="#41433a", error="#ffa08c"),
}


def icon(name):
    return QIcon(str(STATIC / f"{name}.svg"))


class TextEditor(QDialog):
    """Review and fix a book's text before narration. Works on a copy; the original file stays as it is."""

    def __init__(self, studio, chapters):
        super().__init__(studio)
        self.studio = studio
        self.chapters = [[title, tidy(text)] for title, text in chapters]
        self.history, self.current = [], -1
        self.setWindowTitle("Edit book text")
        self.resize(1000, 700)
        layout = QVBoxLayout(self)
        fixes = QHBoxLayout()
        for name, fix in FIXES.items():
            fixes.addWidget(tip(button(name, lambda _=False, f=fix, n=name: self.apply_fix(n, f)),
                                fix.__doc__.replace("\\n", "↵") + "\nApplies to every chapter."))
        fixes.addWidget(tip(button("Undo", self.undo), "Undo the last fix, replacement or chapter change."))
        layout.addLayout(fixes)
        self.find, self.replacement = QLineEdit(), QLineEdit()
        self.find.setPlaceholderText("Find")
        self.replacement.setPlaceholderText("Replace with")
        self.regex = tip(QCheckBox("Regex"), "Treat Find as a regular expression; use \\1 for groups in the replacement.")
        self.case = QCheckBox("Match case")
        layout.addLayout(row(self.find, self.replacement, self.regex, self.case,
                             tip(button("Replace all", self.replace), "Replace in every chapter.")))
        body = QHBoxLayout()
        side = QVBoxLayout()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self.show_chapter)
        side.addWidget(self.list, 1)
        side.addWidget(tip(button("Merge with next", self.merge), "Join this chapter and the next one."))
        side.addWidget(tip(button("Split at cursor", self.split), "Start a new chapter where the text cursor is."))
        side.addWidget(tip(button("Delete chapter", self.delete), "Leave this chapter out of the book."))
        body.addLayout(side, 1)
        main = QVBoxLayout()
        self.title = tip(QLineEdit(), "Chapter title, used for file names, tags and chapter marks.")
        self.text = QPlainTextEdit()
        self.text.textChanged.connect(self.count_words)
        self.words = label("", "subtle")
        main.addWidget(self.title)
        main.addWidget(self.text, 1)
        main.addWidget(self.words)
        body.addLayout(main, 3)
        layout.addLayout(body, 1)
        self.note = label("Fixes and replacements change every chapter. Typing changes only the chapter you see.", "subtle")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        layout.addLayout(row(
            tip(button("Use selection as preview text", self.to_preview), "Hear how a tricky passage will sound."),
            QWidget(), button("Cancel", self.reject), button("Save and use", self.save, "primary")))
        self.refresh(0)

    def commit(self):
        if 0 <= self.current < len(self.chapters):
            self.chapters[self.current] = [self.title.text().strip(), self.text.toPlainText()]

    def remember(self):
        self.commit()
        self.history.append([list(c) for c in self.chapters])
        del self.history[:-30]

    def refresh(self, select):
        self.list.blockSignals(True)
        self.list.clear()
        for i, (title, text) in enumerate(self.chapters, 1):
            self.list.addItem(f"{title or f'Chapter {i}'}   ·   {len(text.split()):,} words")
        self.list.blockSignals(False)
        self.current = -1
        self.list.setCurrentRow(max(0, min(select, len(self.chapters) - 1)))
        self.show_chapter(self.list.currentRow())

    def show_chapter(self, index):
        self.commit()
        self.current = index
        if 0 <= index < len(self.chapters):
            self.title.setText(self.chapters[index][0])
            self.text.setPlainText(self.chapters[index][1])

    def count_words(self):
        self.words.setText(f"{len(self.text.toPlainText().split()):,} words in this chapter")

    def apply_fix(self, name, fix):
        self.remember()
        total = 0
        for chapter in self.chapters:
            chapter[1], changed = fix(chapter[1])
            chapter[1] = tidy(chapter[1])
            total += changed
        self.refresh(self.current)
        self.note.setText(f"{name}: {total} change(s)." + ("" if total else "  Nothing to change."))

    def replace(self):
        self.remember()
        total = 0
        try:
            for chapter in self.chapters:
                chapter[1], changed = replace_all(chapter[1], self.find.text(), self.replacement.text(),
                                                  regex=self.regex.isChecked(), match_case=self.case.isChecked())
                total += changed
        except Exception as exc:  # A bad pattern, or a group the pattern does not have.
            self.history.pop()
            return self.note.setText(f"Cannot replace: {exc}")
        self.refresh(self.current)
        self.note.setText(f"Replaced {total} time(s).")

    def merge(self):
        if self.current + 1 >= len(self.chapters):
            return self.note.setText("The last chapter has no next chapter to merge with.")
        self.remember()
        nxt = self.chapters.pop(self.current + 1)
        self.chapters[self.current][1] += "\n\n" + nxt[1]
        self.refresh(self.current)

    def split(self):
        cursor = self.text.textCursor().position()
        text = self.text.toPlainText()
        if not text[:cursor].strip() or not text[cursor:].strip():
            return self.note.setText("Put the text cursor inside the chapter, where the new chapter should start.")
        self.remember()
        title = self.chapters[self.current][0]
        self.chapters[self.current][1] = text[:cursor].strip()
        self.chapters.insert(self.current + 1, [f"{title} (continued)", text[cursor:].strip()])
        self.refresh(self.current + 1)

    def delete(self):
        if len(self.chapters) < 2:
            return self.note.setText("A book needs at least one chapter.")
        self.remember()
        del self.chapters[self.current]
        self.refresh(self.current)

    def undo(self):
        if not self.history:
            return self.note.setText("Nothing to undo.")
        self.current = -1
        self.chapters = self.history.pop()
        self.refresh(self.list.currentRow())
        self.note.setText("Undone.")

    def to_preview(self):
        text = self.text.textCursor().selectedText().replace("\u2029", "\n").strip()
        if not text:
            return self.note.setText("Select some text first.")
        self.studio.sample.setPlainText(text[:500])
        self.note.setText("Copied to the voice preview" + (" (first 500 characters)." if len(text) > 500 else "."))

    def save(self):
        self.commit()
        try:
            path = save_edited(self.studio.original_book or self.studio.book, [tuple(c) for c in self.chapters])
        except (OSError, ValueError) as exc:
            return self.note.setText(str(exc))
        self.studio.use_text(path)
        self.accept()


def megabytes(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


class ModelsDialog(QDialog):
    """Download models ahead of time, see what they take on disk, and work without internet."""

    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.setWindowTitle("Models and offline use")
        self.resize(820, 520)
        layout = QVBoxLayout(self)
        self.offline = tip(QCheckBox("Work offline: never contact Hugging Face"),
                           "Engines load only models already on this computer, so nothing waits on the network.\n"
                           "Download what you need first. Applies from the next narration.")
        self.offline.setChecked(catalog.offline())
        self.offline.toggled.connect(studio.set_offline)
        layout.addWidget(self.offline)
        where = label(f"Models are kept in {catalog.hub_cache()}", "subtle")
        where.setWordWrap(True)
        where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addLayout(row(where, button("Open folder", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(catalog.hub_cache()))))))
        self.grid = QFormLayout()
        self.grid.setVerticalSpacing(12)
        layout.addLayout(self.grid)
        layout.addStretch()
        self.rows = {}
        for model in catalog.CATALOG:
            state = label("", "subtle")
            state.setWordWrap(True)
            state.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            get = button("Download", lambda _=False, m=model: studio.download_model(m))
            drop = button("Delete", lambda _=False, m=model: studio.delete_model(m))
            text = label(model.name + ("" if model.name.startswith(model.engine) else f"  ·  for {model.engine}")
                         + f"\n{model.note}", "")
            text.setWordWrap(True)
            panel = QWidget()
            line = row(state, get, drop)
            line.setStretch(0, 1)
            line.setContentsMargins(0, 0, 0, 0)
            panel.setLayout(line)
            self.grid.addRow(text, panel)
            self.rows[model.key] = state, get, drop
        for name, (package, extra) in catalog.SELF_MANAGED.items():
            ready = catalog.installed(package)
            note = label(f"{name}: " + ("downloads its own model on first use." if ready else
                         f"not installed. Install it with: pip install \"book2speech[{extra}]\""), "subtle")
            note.setWordWrap(True)
            note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.grid.addRow(note)
        spacy = catalog.installed("en_core_web_sm")
        hint = label("Kokoro's English pronunciation data (spaCy en_core_web_sm): " +
                     ("installed." if spacy else "missing. Install requirements-kokoro.txt, or Kokoro fetches it on first use."), "subtle")
        hint.setWordWrap(True)
        self.grid.addRow(hint)
        layout.addWidget(button("Close", self.close))
        self.refresh()

    def refresh(self):
        busy = bool(self.studio.task)
        for model in catalog.CATALOG:
            state, get, drop = self.rows[model.key]
            if not catalog.installed(model.package):
                state.setText(f"{model.engine} is not installed. Install it with: pip install \"book2speech[{model.extra}]\"")
                get.hide()
                drop.hide()
                continue
            get.show()
            drop.show()
            kind, size = catalog.status(model)
            state.setText({"complete": f"Downloaded · {megabytes(size)}", "partial": f"Partly downloaded · {megabytes(size)}",
                           "missing": "Not downloaded" + ("  · optional" if model.optional else "")}[kind])
            get.setText("Continue" if kind == "partial" else "Download")
            get.setEnabled(kind != "complete" and not busy and not catalog.offline())
            get.setToolTip("Switch off offline work to download." if catalog.offline() else "")
            drop.setEnabled(kind != "missing" and not busy)


STATUS = {"waiting": "Waiting", "running": "Narrating", "done": "Done", "failed": "Failed", "stopped": "Stopped"}


class QueueDialog(QDialog):
    """Books waiting to be narrated. Each keeps the settings it was added with; hover to see them."""

    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.setWindowTitle("Book queue")
        self.resize(760, 480)
        layout = QVBoxLayout(self)
        intro = label("Books are narrated one after another, each with the settings it had when you added it. "
                      "Hover over a book to see them. Stop pauses the queue; a stopped book continues from its "
                      "finished chapters.", "subtle")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.itemDoubleClicked.connect(lambda item: self.studio.open_queue_folder(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.list, 1)
        self.start_button = button("Start queue", studio.toggle_queue, "primary")
        layout.addLayout(row(
            tip(button("Add books…", studio.choose_queue_books), "Add books with the current settings, all chapters."),
            tip(button("Apply current settings", lambda: studio.apply_settings_to(self.selected())),
                "Give the selected books the current narrator and export settings. Their chapters and tags stay."),
            tip(button("Run again", lambda: studio.requeue(self.selected())), "Put finished, failed or stopped books back in line."),
            tip(button("Open folder", lambda: [studio.open_queue_folder(i) for i in self.selected()[:1]]),
                "Open the output folder of the selected book.")))
        layout.addLayout(row(
            button("Move up", lambda: studio.move_in_queue(self.selected(), -1)),
            button("Move down", lambda: studio.move_in_queue(self.selected(), 1)),
            button("Remove", lambda: studio.remove_from_queue(self.selected())),
            button("Clear finished", studio.clear_finished), self.start_button))
        self.refresh()

    def selected(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.list.selectedItems()]

    def refresh(self):
        chosen = set(self.selected())
        self.list.clear()
        for entry in self.studio.queue:
            state = STATUS.get(entry.status, entry.status) + (f" · {entry.message}" if entry.message else "")
            item = QListWidgetItem(f"{entry.title}\n{state}")
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            item.setToolTip(f"{entry.summary()}\nBook: {entry.book}\nOutput: {entry.folder or entry.root}")
            self.list.addItem(item)
            item.setSelected(entry.id in chosen)
        running = self.studio.queue_running
        self.start_button.setText("Stop queue" if running else "Start queue")
        self.start_button.setEnabled(running or any(e.status in ("waiting", "stopped") for e in self.studio.queue))


class Task(QThread):
    update = pyqtSignal(dict)

    def __init__(self, work, *args):
        super().__init__()
        self.work = work
        self.args = args

    def run(self):
        try:
            with closing(self.work(*self.args)) as events:
                for event in events:
                    if self.isInterruptionRequested():
                        self.update.emit({"type": "stopped"})
                        return
                    self.update.emit(event)
        except Exception as exc:
            if self.isInterruptionRequested():
                self.update.emit({"type": "stopped"})
            else:
                self.update.emit({"type": "error", "message": str(exc) or type(exc).__name__})


def inspect_book(path, pages):
    book = load_book(path, pdf_pages=pages)
    if not book.chapters:
        raise ValueError("No readable chapters found.")
    yield dict(type="book", path=path, pages=pages, title=book.title, author=book.author, cover=book.cover,
               page_count=book.page_count, page_kind=book.page_kind,
               chapters=[(c.index, c.title, len(c.text.split())) for c in book.chapters])


def label(text, name=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(name)
    return widget


def button(text, action, name="", symbol=None):
    widget = QPushButton(text)
    widget.setObjectName(name)
    if symbol:
        widget.setIcon(icon(symbol))
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.clicked.connect(action)
    return widget


def combo(items, tip=""):
    widget = QComboBox()
    if isinstance(items, dict):
        for text, data in items.items():
            widget.addItem(text, data)
    else:
        widget.addItems(list(items))
    widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    widget.setToolTip(tip)
    return widget


def tip(widget, text):
    widget.setToolTip(text)
    return widget


def get_value(widget):
    if isinstance(widget, QComboBox):
        return str(widget.currentData()) if widget.currentData() is not None else widget.currentText()
    if isinstance(widget, QLineEdit):
        return widget.text()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    return widget.value()


def set_value(widget, value):
    if isinstance(widget, QComboBox):
        for i in range(widget.count()):
            if str(widget.itemData(i)) == str(value) or widget.itemText(i) == str(value):
                widget.setCurrentIndex(i)
                return
        if widget.isEditable():
            widget.setCurrentText(str(value))
    elif isinstance(widget, QLineEdit):
        widget.setText(str(value))
    elif isinstance(widget, QCheckBox):
        widget.setChecked(value in (True, "true"))
    else:
        widget.setValue(type(widget.value())(value))


class Guide(QDialog):
    def __init__(self, parent, anchor="start"):
        super().__init__(parent)
        self.setWindowTitle("Book2Speech guide")
        self.resize(780, 660)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        colors = THEMES[getattr(parent, "theme", "light")]
        self.browser.document().setDefaultStyleSheet(
            f"a {{ color: {colors['accent']}; }} th {{ background: {colors['soft']}; }}")
        self.browser.setSource(QUrl.fromLocalFile(str(STATIC / "guide.html")))
        layout.addWidget(self.browser)
        layout.addLayout(row(button("Contents", lambda: self.browser.scrollToAnchor("start")),
                             QWidget(), button("Close", self.close)))
        QTimer.singleShot(0, lambda: self.browser.scrollToAnchor(anchor))


def row(*widgets):
    layout = QHBoxLayout()
    for widget in widgets:
        layout.addWidget(widget)
    return layout


def heading(title, symbol):
    layout = row(label(symbol, "index"), label(title.upper(), "title"))
    layout.setSpacing(10)
    layout.addStretch()
    return layout


def card(parent, title, symbol):
    frame = QFrame()
    frame.setObjectName("card")
    parent.addWidget(frame)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(21, 18, 21, 18)
    layout.setSpacing(11)
    layout.addLayout(heading(title, symbol))
    layout.addSpacing(3)
    return layout


def clock(ms):
    minutes, seconds = divmod(ms // 1000, 60)
    return f"{minutes}:{seconds:02d}"


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Book2Speech")
        self.setWindowIcon(QIcon(str(STATIC / "book.svg")))
        self.settings = QSettings("Book2Speech", "Studio")
        self.setAcceptDrops(True)
        available = self.screen().availableGeometry()
        self.resize(min(1080, available.width()), min(840, available.height() - 40))
        self.book = self.folder = self.task = None
        self.applied_pages = ""
        self.original_book = None  # The source file while an edited copy is in use.
        self.queue = load_queue()
        self.queue_running, self.queue_item, self.queue_dialog, self.queue_run = False, None, None, []
        self.worker = Worker()
        self.temp = TemporaryDirectory()
        self.closing = False

        canvas = QWidget()
        canvas.setObjectName("canvas")
        self.setCentralWidget(canvas)
        layout = QVBoxLayout(canvas)
        layout.setContentsMargins(22, 14, 22, 18)
        layout.setSpacing(13)
        logo = label("")
        logo.setPixmap(self.windowIcon().pixmap(38, 38))
        header = row(logo, label("Book2Speech", "brand"))
        header.addWidget(label("   AUDIOBOOK STUDIO", "mono"))
        header.addStretch()
        stripes = label("")
        stripes.setPixmap(icon("stripes").pixmap(62, 12))
        header.addWidget(stripes)
        header.addSpacing(10)
        self.theme_button = button("", self.toggle_theme)
        header.addWidget(self.theme_button)
        self.theme = self.settings.value("theme", "light")
        if self.theme not in THEMES:
            self.theme = "light"
        self.apply_theme()
        layout.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(scroll, 1)
        self.controls = QWidget()
        self.controls.setObjectName("canvas")
        scroll.setWidget(self.controls)
        self.columns = columns = QHBoxLayout(self.controls)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(14)
        columns.addLayout(left, 1)
        self.book_panel(card(left, "Book", "01"))
        self.export_panel(card(left, "Export", "03"))
        self.voice_panel(card(columns, "Narrator", "02"))
        columns.setStretch(1, 1)

        self.player_panel(layout)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.progress.hide()
        self.status = label("Ready. Open a book or preview a voice.", "subtle")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stop = button("Stop", self.cancel)
        self.stop.hide()
        self.generate = button("Create audiobook", self.convert, "primary")
        self.generate.setEnabled(False)
        self.enqueue = tip(button("Add to queue", self.add_to_queue),
                           "Keep this book with the current settings in the queue, to narrate later with other books.")
        self.enqueue.setEnabled(False)
        self.queue_button = tip(button("Queue", self.show_queue), "Books waiting to be narrated one after another.")
        actions = row(self.status, self.stop, self.enqueue, self.queue_button, self.generate)
        actions.setStretch(0, 1)
        layout.addLayout(actions)
        self.engine_changed()
        self.build_menus()
        self.queue_changed(save=False)
        self.models_dialog, self.restart_worker = None, False
        saved = self.settings.value("offline")
        if saved is not None:
            catalog.set_offline(saved in (True, "true"))
        self.offline_action.setChecked(catalog.offline())
        self.defaults = {key: get_value(widget) for key, widget in self.remembered().items()}
        self.restore_settings()

    def build_menus(self):
        def action(menu, text, slot, shortcut=None):
            item = QAction(text, self)
            item.triggered.connect(slot)
            if shortcut:
                item.setShortcut(QKeySequence(shortcut))
            menu.addAction(item)
            return item

        bar = self.menuBar()
        files = bar.addMenu("&File")
        action(files, "Open book…", self.choose_book, "Ctrl+O")
        action(files, "Add books to queue…", self.choose_queue_books)
        action(files, "Book queue", self.show_queue, "Ctrl+L")
        self.open_folder_action = action(files, "Open output folder", self.show_folder)
        self.open_folder_action.setEnabled(False)
        files.addSeparator()
        action(files, "Quit", self.close, "Ctrl+Q")
        settings = bar.addMenu("&Settings")
        action(settings, "Models and offline use…", self.show_models)
        self.offline_action = action(settings, "Work offline", lambda on: self.set_offline(on))
        self.offline_action.setCheckable(True)
        action(settings, "Open voice library", self.open_library)
        settings.addSeparator()
        action(settings, "Reset settings to defaults", self.reset_settings)
        helps = bar.addMenu("&Help")
        action(helps, "Guide", lambda: self.show_guide("start"), "F1")
        action(helps, "Engines and their options", lambda: self.show_guide(
            GUIDE_ANCHORS.get(ENGINES[self.engine.currentText()], ENGINES[self.engine.currentText()])))
        action(helps, "Voices for audiobooks", lambda: self.show_guide("voices"))
        action(helps, "Export formats and quality", lambda: self.show_guide("export"))
        helps.addSeparator()
        action(helps, "About Book2Speech", self.about)

    def show_guide(self, anchor):
        guide = Guide(self, anchor)
        guide.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        guide.show()

    def about(self):
        try:
            release = version("book2speech")
        except PackageNotFoundError:
            release = "development"
        QMessageBox.about(self, "About Book2Speech",
                          f"Book2Speech {release}\n\nTurns books into narrated audiobooks with local speech models.")

    def open_library(self):
        library().mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(library())))

    def remembered(self):
        """Settings kept between sessions. Engine and format come first: they decide the other choices."""
        return {"engine": self.engine, "format": self.format, "language": self.language, "voice": self.voice,
                "mode": self.mode, "saved_voice": self.saved, "design": self.design, "style": self.style,
                "steps": self.steps, "speed": self.speed, "code": self.code, "model": self.model, "controls": self.controls,
                "quality": self.quality, "files": self.files, "gap": self.gap, "master": self.master,
                "subtitles": self.subtitles, "subtitle_format": self.subtitle_format,
                "chunk": self.chunk, "flexible": self.flexible, "narrator": self.narrator_name, "output": self.output}

    def restore_settings(self):
        for key, widget in self.remembered().items():
            value = self.settings.value("options/" + key)
            if value is not None:
                try:
                    set_value(widget, value)
                except (TypeError, ValueError):
                    pass  # A value from an older version; keep the default.

    def save_settings(self):
        for key, widget in self.remembered().items():
            self.settings.setValue("options/" + key, get_value(widget))

    def reset_settings(self):
        if self.task:
            return
        self.settings.remove("options")
        for key, widget in self.remembered().items():
            set_value(widget, self.defaults[key])
        self.message("Settings are back to their defaults.")

    def apply_theme(self):
        sheet = (STATIC / "desktop.qss").read_text()
        for token, color in THEMES[self.theme].items():
            sheet = sheet.replace("@" + token, color)
        self.setStyleSheet(sheet.replace("@static", STATIC.as_posix()))
        dark = self.theme == "dark"
        self.theme_button.setText(" Light" if dark else " Dark")
        self.theme_button.setIcon(icon("sun" if dark else "moon"))

    def toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        self.apply_theme()
        self.settings.setValue("theme", self.theme)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "columns"):
            narrow = self.width() < 870
            self.columns.setDirection(QBoxLayout.Direction.TopToBottom if narrow
                                      else QBoxLayout.Direction.LeftToRight)

    def book_panel(self, layout):
        self.empty = QFrame()
        self.empty.setObjectName("empty")
        note = QVBoxLayout(self.empty)
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        note.setSpacing(8)
        art = label("")
        art.setPixmap(icon("cassette").pixmap(236, 135))
        note.addWidget(art, alignment=Qt.AlignmentFlag.AlignCenter)
        note.addWidget(label("Drop a book here", "subtitle"), alignment=Qt.AlignmentFlag.AlignCenter)
        supported = sorted(get_available_formats() - {".docsx", ".htm"})
        types = " · ".join(ext[1:].upper() for ext in supported[:7])
        if len(supported) > 7:
            types += "\n" + " · ".join(ext[1:].upper() for ext in supported[7:])
        formats = label(types, "mono")
        formats.setWordWrap(True)
        formats.setMinimumWidth(295)
        formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        note.addWidget(formats)
        note.addSpacing(4)
        note.addWidget(button("Browse files", self.choose_book, "browse"),
                       alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self.loaded = QWidget()
        self.loaded.hide()
        panel = QVBoxLayout(self.loaded)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(10)
        layout.addWidget(self.loaded, 1)
        self.title = label("", "subtitle")
        self.title.setWordWrap(True)
        self.edit_button = tip(button("Edit text", self.edit_text),
                               "Review and fix the text before narration: broken lines, glued words, page numbers,\n"
                               "chapter titles and splits. Your original file is not changed.")
        self.original_button = tip(button("Use original", self.use_original), "Go back to the book's original text.")
        self.original_button.hide()
        pick = row(self.title, self.edit_button, self.original_button, button("Replace", self.choose_book))
        pick.setStretch(0, 1)
        panel.addLayout(pick)
        self.page_info = label("", "subtle")
        self.page_info.setWordWrap(True)
        panel.addWidget(self.page_info)
        self.intervals = QCheckBox("Multiple intervals")
        self.intervals.toggled.connect(self.page_mode)
        self.first_page, self.last_page = QSpinBox(), QSpinBox()
        for spin, name in [(self.first_page, "From"), (self.last_page, "To")]:
            spin.setPrefix(name + "  ")
            spin.setAccessibleName(name + " page")
            spin.setRange(1, 1)
            spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            spin.valueChanged.connect(self.selection_changed)
        self.pages = QLineEdit()
        self.pages.setPlaceholderText("3-8, 12, 20-25")
        self.pages.setAccessibleName("Page intervals")
        self.pages.hide()
        self.apply = button("Apply", self.reload)
        self.pages.returnPressed.connect(self.reload)
        panel.addLayout(row(self.first_page, self.last_page, self.pages, self.apply))
        panel.addLayout(row(self.intervals, button("All pages", self.reset_pages)))
        self.count = label("Chapters", "subtle")
        choices = row(self.count, button("All", lambda: self.select(True)),
                      button("None", lambda: self.select(False)))
        choices.setStretch(0, 1)
        panel.addLayout(choices)
        self.chapters = QListWidget()
        self.chapters.setAcceptDrops(False)
        self.chapters.setMinimumHeight(134)
        self.chapters.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.chapters.itemChanged.connect(self.selection_changed)
        self.pages.textChanged.connect(self.selection_changed)
        panel.addWidget(self.chapters, 1)

    def export_panel(self, layout):
        self.export_form = form = QFormLayout()
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        self.format = combo({FORMAT_NAMES[key]: key for key in FORMATS},
                            "WAV and FLAC keep every detail. MP3 plays everywhere. Opus makes the smallest files.\n"
                            "M4B is the audiobook format: one file with chapter marks and a cover.")
        self.quality = combo([], "Bitrate. Speech needs far less than music: higher values mostly make files bigger.")
        self.files = combo(FILES, "One file per chapter, one audiobook file with chapter marks, or both.")
        self.gap = tip(QDoubleSpinBox(), "Silence between chapters in the single audiobook file.")
        self.gap.setRange(0, 10)
        self.gap.setSingleStep(0.5)
        self.gap.setValue(2)
        self.gap.setSuffix(" s")
        self.master = tip(QCheckBox("Even audiobook loudness"),
                          "Evens out loudness to −18 LUFS with peaks at or below −3 dB, a common audiobook target,\n"
                          "so every chapter plays at the same volume. Needs ffmpeg.")
        self.master.setChecked(bool(shutil.which("ffmpeg")))
        self.subtitles = combo(SUBTITLES, "Subtitle files beside the audio, one caption per sentence or per short phrase.\n"
                                          "Timing follows the narration's pauses; use them in video, or in players that show text.")
        self.subtitle_format = combo({"SRT": "srt", "WebVTT": "vtt"},
                                     "SRT works in most players and video editors. WebVTT is for web pages.")
        self.chunk = tip(QSpinBox(), "The largest piece of text the engine reads at once. Pieces end at sentences where possible.\n"
                                     "If a piece does not fit in GPU memory, it is split smaller on its own.")
        self.chunk.setRange(80, 2000)
        self.chunk.setValue(450)
        self.chunk.setSuffix(" chars")
        self.flexible = tip(QCheckBox("Allow up to 20% extra to finish a sentence"),
                            "Lets a piece run a little longer so it ends at a sentence, not mid-sentence.")
        self.flexible.setChecked(True)
        self.book_title = tip(QLineEdit(), "Album and title tag of the audio files. Taken from the book when you open it.")
        self.author = tip(QLineEdit(), "Artist tag of the audio files. Taken from the book when it names an author.")
        self.narrator_name = tip(QLineEdit(), "Narrator, written as the composer tag as audiobook apps expect.")
        self.narrator_name.setPlaceholderText("Optional")
        self.cover = None
        self.cover_image = label("", "subtle")
        self.cover_image.setFixedSize(44, 44)
        self.cover_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cover_panel = QWidget()
        cover_row = row(self.cover_image, button("Choose…", self.choose_cover), button("None", lambda: self.set_cover(None)))
        cover_row.setContentsMargins(0, 0, 0, 0)
        cover_row.addStretch()
        self.cover_panel.setLayout(cover_row)
        self.cover_panel.setToolTip("Cover art embedded in FLAC, MP3 and M4B files. EPUB books bring their own.")
        for title, field in [("Format", self.format), ("Quality", self.quality), ("Files", self.files),
                             ("Chapter gap", self.gap), ("", self.master), ("Subtitles", self.subtitles),
                             ("Subtitle format", self.subtitle_format), ("Chunk", self.chunk), ("", self.flexible),
                             ("Title", self.book_title), ("Author", self.author), ("Narrator", self.narrator_name),
                             ("Cover", self.cover_panel)]:
            form.addRow(title, field)
        self.output = tip(QLineEdit(str(Path(os.getenv("BOOK2SPEECH_OUTPUT", "~/Book2Speech")).expanduser())),
                          "Each book gets a folder here, and each run a dated subfolder inside it.")
        layout.addWidget(label("Output folder", "subtle"))
        layout.addLayout(row(self.output, button(" Browse", self.choose_output, symbol="folder")))
        self.format.currentIndexChanged.connect(self.format_changed)
        self.files.currentIndexChanged.connect(self.format_changed)
        self.subtitles.currentIndexChanged.connect(self.format_changed)
        self.format_changed()
        self.set_cover(None)

    def format_changed(self):
        spec = FORMATS[self.format.currentData()]
        # A bitrate means different quality in another codec: a new format starts at its recommended rate.
        chosen = self.quality.currentData() if self.format.currentData() == getattr(self, "quality_format", None) else None
        self.quality_format = self.format.currentData()
        self.quality.blockSignals(True)
        self.quality.clear()
        for rate in spec.bitrates:
            self.quality.addItem(f"{rate} kbps" + ("   · recommended" if rate == spec.default else ""), rate)
        self.quality.setCurrentIndex(max(0, self.quality.findData(chosen if chosen in spec.bitrates else spec.default)))
        self.quality.blockSignals(False)
        if spec.book_only:
            self.files.blockSignals(True)
            self.files.setCurrentIndex(self.files.findData("book"))
            self.files.blockSignals(False)
        self.files.setEnabled(not spec.book_only)
        self.export_form.setRowVisible(self.quality, bool(spec.bitrates))
        self.export_form.setRowVisible(self.gap, self.files.currentData() != "chapters")
        self.export_form.setRowVisible(self.cover_panel, spec.cover)
        self.export_form.setRowVisible(self.subtitle_format, self.subtitles.currentData() != "off")

    def choose_cover(self):
        path, _ = QFileDialog.getOpenFileName(self, "Cover image", "", "Images (*.jpg *.jpeg *.png)")
        if path:
            self.set_cover(Path(path).read_bytes())

    def set_cover(self, data):
        image = QPixmap()
        if data and not image.loadFromData(data):
            return self.message("That image cannot be read. Choose a JPEG or PNG file.", True)
        self.cover = data or None
        if self.cover:
            self.cover_image.setPixmap(image.scaled(44, 44, Qt.AspectRatioMode.KeepAspectRatio,
                                                    Qt.TransformationMode.SmoothTransformation))
        else:
            self.cover_image.setText("none")

    def voice_panel(self, layout):
        self.form = QFormLayout()
        self.form.setVerticalSpacing(8)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(self.form)
        self.engine = combo(ENGINES, "The speech model. OmniVoice and ZONOS suit Hungarian; Kokoro has the most natural English voices.\n"
                                     "Press F1 for what each engine does best.")
        self.engine.setCurrentIndex(list(ENGINES.values()).index(studio_engine()))
        self.language = combo(LANGUAGES, "The language of the book.")
        self.voice = combo([], "A built-in voice of this engine.")
        self.mode = combo(["Design a voice", "Clone from sample", "Saved voice"],
                          "Design: a new voice from a few attributes. Clone: copy a short recording.\n"
                          "Saved: a voice you kept, which sounds the same every time.")
        self.saved = combo(list_voices(), "Voices you saved after a preview. They live in your voice library.")
        self.saved.setPlaceholderText("No saved voices yet")
        self.saved_panel = QWidget()
        saved_row = row(self.saved, button("Delete", self.remove_voice))
        saved_row.setContentsMargins(0, 0, 0, 0)
        self.saved_panel.setLayout(saved_row)
        self.reference_path = None
        self.pick_sample = button("Choose audio…", self.choose_reference, symbol="folder")
        self.pick_sample.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.pick_sample.setToolTip("5–15 s of one speaker in the book's language, without music or echo.\n"
                                    "The clone copies its delivery: pace, warmth and tone.")
        self.transcript = tip(QPlainTextEdit(), "The exact words spoken in the clip. Leave empty to transcribe with Whisper.")
        self.transcript.setPlaceholderText("Exact words spoken in the clip")
        self.transcript.setFixedHeight(70)
        self.ref_hint = label("Use 3–10 s of authorized speech.\nLeave blank to transcribe with Whisper.", "subtle")
        self.ref_hint.setMinimumHeight(2 * self.ref_hint.fontMetrics().lineSpacing() + 4)
        self.transcript_panel = QWidget()
        transcript_layout = QVBoxLayout(self.transcript_panel)
        transcript_layout.setContentsMargins(0, 0, 0, 0)
        transcript_layout.setSpacing(6)
        transcript_layout.addWidget(self.transcript)
        transcript_layout.addWidget(self.ref_hint)
        self.transcript_panel.setMinimumHeight(transcript_layout.minimumSize().height())
        self.design = combo(["female, moderate pitch", "male, low pitch", "female, young adult",
                             "male, moderate pitch", "female, whisper", "male, whisper"])
        self.design.setEditable(True)
        self.design.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.design.setToolTip("Comma-separated attributes. OmniVoice understands gender (male, female),\n"
                               "age (child, teenager, young adult, middle-aged, elderly), pitch (very low … very high pitch),\n"
                               "whisper and English accents. For a warm storytelling tone, clone a recording instead.")
        self.style = tip(QLineEdit("A warm audiobook narrator with natural pauses."),
                         "Describe the voice in a sentence, for example: A calm female narrator with a slow, warm voice.")
        self.controls = tip(QLineEdit(), "Optional, and only with a ZONOS server: enter its address in Model override.\n"
                                         "For example raspy=3, deep=2, age=1, calm=3. The guide lists them all.")
        self.controls.setPlaceholderText("raspy=3, deep=2 (needs a server)")
        self.steps = combo(["32 · Standard", "16 · Fast", "64 · Best"],
                           "Refinement passes per sentence. 16 is about twice as fast as 32; 64 takes about twice as long\n"
                           "and may sound slightly cleaner.")
        self.speed = tip(QDoubleSpinBox(), "Reading speed. 0.9–0.95× often sounds more relaxed for storytelling.")
        self.speed.setRange(0.7, 1.3)
        self.speed.setSingleStep(.05)
        self.speed.setValue(1)
        self.speed.setSuffix(" ×")
        self.code = tip(QLineEdit("a"), "How Kokoro reads the text: a American English, b British English, e Spanish,\n"
                                        "f French, h Hindi, i Italian, p Brazilian Portuguese, j Japanese, z Mandarin.")
        self.model = tip(QLineEdit(), "Another model of this engine, such as a Hugging Face id. Leave empty for the default.\n"
                                      "For ZONOS it can be the address of a ZONOS server, such as http://127.0.0.1:1919.")
        self.model.setPlaceholderText("Engine default")
        for title, field in [("Engine", self.engine), ("Language", self.language),
                             ("Voice source", self.mode), ("Saved voice", self.saved_panel),
                             ("Recording", self.pick_sample),
                             ("Transcript", self.transcript_panel),
                             ("Voice design", self.design), ("Speaker", self.voice),
                             ("Delivery", self.style), ("Voice controls", self.controls), ("Language code", self.code),
                             ("Speed", self.speed), ("Diffusion steps", self.steps),
                             ("Model override", self.model)]:
            self.form.addRow(title, field)
            if field == self.design:
                self.hint = label("Choose a preset or type your own attributes.", "subtle")
                self.hint.setWordWrap(True)
                self.form.addRow("", self.hint)
        layout.addSpacing(8)
        layout.addLayout(heading("Voice preview", "▶"))
        self.sample = tip(QPlainTextEdit(), "Up to 500 characters to narrate with the current settings.")
        self.sample.setAcceptDrops(False)
        self.sample.setMinimumHeight(90)
        self.sample.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        layout.addWidget(self.sample, 1)
        self.save_voice_button = button(" Save voice", self.store_voice)
        self.save_voice_button.setToolTip("Keep the voice of the last preview (OmniVoice, or a ZONOS clone with a transcript), so the whole book\n"
                                          "and later books sound exactly like it.")
        self.save_voice_button.setEnabled(False)
        self.voice_clip = self.voice_text = None
        layout.addLayout(row(button(" Preview voice", self.preview_voice, "preview", "play"), self.save_voice_button))
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.engine.currentIndexChanged.connect(self.engine_changed)
        self.design.currentTextChanged.connect(self.voice_changed)
        self.saved.currentIndexChanged.connect(self.voice_changed)
        self.language.currentIndexChanged.connect(self.reset_sample)

    def player_panel(self, layout):
        self.audio = QAudioOutput(self)
        self.player = QMediaPlayer(self)
        self.player.setAudioOutput(self.audio)
        self.tracks = combo([])
        self.tracks.setPlaceholderText("No audio yet")
        self.tracks.setMinimumWidth(180)
        self.tracks.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tracks.activated.connect(self.play_track)
        self.play = button(" Play", self.toggle_play, symbol="play")
        self.play.setEnabled(False)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 0)
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.time = label("0:00 / 0:00", "subtle")
        self.player.durationChanged.connect(self.seek.setMaximum)
        self.player.positionChanged.connect(self.position)
        self.player.playbackStateChanged.connect(self.playback_changed)
        self.player.errorOccurred.connect(lambda: self.message(self.player.errorString(), True))
        self.open_folder = button("Open folder", self.show_folder)
        self.open_folder.setEnabled(False)
        bar = row(self.play, self.tracks, self.seek, self.time, self.open_folder)
        bar.setStretch(1, 2)
        bar.setStretch(2, 3)
        self.player_bar = QFrame()
        self.player_bar.setObjectName("card")
        bar.setContentsMargins(12, 8, 12, 8)
        self.player_bar.setLayout(bar)
        self.player_bar.hide()
        layout.addWidget(self.player_bar)

    def playback_changed(self, state):
        active = state == QMediaPlayer.PlaybackState.PlayingState
        self.play.setText(" Pause" if active else " Play")
        self.play.setIcon(icon("pause" if active else "play"))

    def position(self, ms):
        if not self.seek.isSliderDown():
            self.seek.setValue(ms)
        self.time.setText(f"{clock(ms)} / {clock(self.player.duration())}")

    def add_track(self, title, path, autoplay=False):
        self.player_bar.show()
        self.tracks.addItem(title, str(path.absolute()))
        if self.tracks.currentIndex() < 0:
            self.tracks.setCurrentIndex(0)
        self.play.setEnabled(True)
        if autoplay:
            self.tracks.setCurrentIndex(self.tracks.count() - 1)
            self.play_track()

    def play_track(self):
        source = QUrl.fromLocalFile(self.tracks.currentData())
        if source != self.player.source():
            self.player.setSource(source)
        self.player.play()

    def toggle_play(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.play_track()

    def show_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder.absolute())))

    def engine_changed(self):
        engine = ENGINES[self.engine.currentText()]
        self.model.clear()
        self.voice.clear()
        self.voice.addItems([v["id"] for v in list_engine_voices(engine)])
        for field, visible in [
            (self.voice, self.voice.count() > 0 and engine not in CLONING),  # Else mode_changed decides.
            (self.language, engine in MULTILINGUAL),
            (self.mode, engine in CLONING), (self.steps, engine == "omnivoice"),
            (self.code, engine == "kokoro"), (self.style, engine == "parler"),
            (self.controls, engine == "zonos"),
            (self.speed, engine in {"omnivoice", "kokoro", "zonos", "supertonic"}),
            (self.model, engine != "kokoro"),
        ]:
            self.form.setRowVisible(field, visible)
        self.mode.setItemText(0, "Built-in voice" if engine == "zonos" else "Design a voice")
        self.mode_changed()
        self.reset_sample()

    def mode_changed(self):
        engine = ENGINES[self.engine.currentText()]
        cloning = engine in CLONING
        source = self.mode.currentIndex()
        for field in (self.design, self.hint):
            self.form.setRowVisible(field, engine == "omnivoice" and source == 0)
        if engine == "zonos":
            self.form.setRowVisible(self.voice, source == 0)
        for field in (self.pick_sample, self.transcript_panel):
            self.form.setRowVisible(field, cloning and source == 1)
        self.form.setRowVisible(self.saved_panel, cloning and source == 2)
        self.voice_changed()

    def voice_changed(self):
        # A saved clip belongs to the preview that made it; a new voice must be previewed first.
        self.voice_clip = None
        self.save_voice_button.setEnabled(False)

    def choose_reference(self):
        path, _ = QFileDialog.getOpenFileName(self, "Voice sample", "", "Voice recordings (*.wav *.flac *.mp3)")
        if path:
            self.reference_path = Path(path)
            self.pick_sample.setToolTip(path)
            self.pick_sample.setText(self.pick_sample.fontMetrics().elidedText(
                self.reference_path.name, Qt.TextElideMode.ElideMiddle, max(100, self.pick_sample.width() - 60)))
            self.transcript.clear()

    def options(self):
        engine = ENGINES[self.engine.currentText()]
        language = LANGUAGES[self.language.currentText()] if engine in MULTILINGUAL else "en"
        style = {"omnivoice": self.design.currentText(), "parler": self.style.text(),
                 "zonos": self.controls.text()}.get(engine, "")
        options = dict(engine_name=engine, language=language, style_prompt=style.strip(),
                    speed=self.speed.value() if engine in {"omnivoice", "kokoro", "zonos", "supertonic"} else 1,
                    steps=int(self.steps.currentText().split()[0]), voice=self.voice.currentText(),
                    model_name=self.model.text().strip() or None, lang_code=self.code.text().strip())

        if engine == "omnivoice" and self.mode.currentIndex() > 0:
            options["style_prompt"] = ""
        if engine in CLONING and self.mode.currentIndex() == 1:
            options.update(reference_path=self.reference_path, ref_text=self.transcript.toPlainText())
        elif engine in CLONING and self.mode.currentIndex() == 2:
            clip, text = voice_files(self.saved.currentText()) if self.saved.currentText() else (None, "")
            options.update(reference_path=clip, ref_text=text)
        return options

    def store_voice(self):
        name, ok = QInputDialog.getText(self, "Save voice", "Name for this voice:")
        if not ok or not name.strip():
            return
        if name.strip() in list_voices() and QMessageBox.question(
                self, "Save voice", f"Replace the saved voice “{name.strip()}”?") != QMessageBox.StandardButton.Yes:
            return
        try:
            name = save_voice(name, Path(self.voice_clip), self.voice_text or "")
        except (OSError, ValueError) as exc:
            return self.message(str(exc), True)
        self.refresh_voices(name)
        self.mode.setCurrentIndex(2)
        self.message(f"Saved “{name}”. Previews and books now use exactly this voice.")

    def remove_voice(self):
        name = self.saved.currentText()
        if name and QMessageBox.question(self, "Delete voice", f"Delete the saved voice “{name}”?") == QMessageBox.StandardButton.Yes:
            delete_voice(name)
            self.refresh_voices()

    def refresh_voices(self, select=None):
        self.saved.blockSignals(True)
        self.saved.clear()
        self.saved.addItems(list_voices())
        if select:
            self.saved.setCurrentText(select)
        self.saved.blockSignals(False)

    def reset_sample(self):
        self.sample.setPlainText(SAMPLES[self.options()["language"]])

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Output folder", self.output.text())
        if path:
            self.output.setText(path)

    def choose_book(self):
        extensions = " ".join("*" + x for x in sorted(get_available_formats()))
        path, _ = QFileDialog.getOpenFileName(self, "Open book", "", f"Books ({extensions})")
        if path:
            self.read_book(Path(path))

    def dragEnterEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        if paths and all(path.suffix.lower() in get_available_formats() for path in paths) \
                and (len(paths) > 1 or not self.task):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        if len(paths) > 1:  # Several books go to the queue with the current settings.
            self.add_files_to_queue(paths)
        elif not self.task:
            self.read_book(paths[0])
        event.acceptProposedAction()

    def page_mode(self):
        multiple = self.intervals.isChecked()
        self.first_page.setVisible(not multiple)
        self.last_page.setVisible(not multiple)
        self.pages.setVisible(multiple)
        self.selection_changed()

    def page_spec(self):
        if self.intervals.isChecked():
            return self.pages.text().strip()
        first, last = self.first_page.value(), self.last_page.value()
        return "" if first == 1 and last == self.last_page.maximum() else f"{first}-{last}"

    def reset_pages(self):
        self.intervals.setChecked(False)
        self.first_page.setValue(1)
        self.last_page.setValue(self.last_page.maximum())
        self.pages.clear()
        if self.applied_pages:
            self.reload()

    def reload(self):
        if self.book:
            if self.intervals.isChecked() and not self.page_spec():
                return self.message("Enter page intervals or choose All pages.", True)
            self.start("Reading selected pages…", inspect_book, self.book, self.page_spec())

    def edit_text(self):
        if self.task or not self.book:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            book = load_book(self.book, pdf_pages=self.applied_pages or None)
        except Exception as exc:
            return self.message(str(exc), True)
        finally:
            QApplication.restoreOverrideCursor()
        editor = TextEditor(self, [(c.title, c.text) for c in book.chapters])
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.open()

    def use_text(self, path):
        """Narrate an edited copy, keeping the book's title, author and cover."""
        self.original_book = self.original_book or self.book
        self.start("Reading the edited text…", inspect_book, path, "")

    def use_original(self):
        if self.original_book and not self.task:
            original, self.original_book = self.original_book, None
            self.read_book(original)

    def read_book(self, path):
        self.original_book = None
        self.start("Reading book…", inspect_book, path, "")

    def selected(self):
        return [str(self.chapters.item(i).data(Qt.ItemDataRole.UserRole))
                for i in range(self.chapters.count())
                if self.chapters.item(i).checkState() == Qt.CheckState.Checked]

    def select(self, checked):
        self.chapters.blockSignals(True)
        for i in range(self.chapters.count()):
            self.chapters.item(i).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.chapters.blockSignals(False)
        self.selection_changed()

    def selection_changed(self):
        n = len(self.selected())
        self.count.setText(f"{n} of {self.chapters.count()} selected")
        valid = self.book and self.applied_pages == self.page_spec()
        if self.intervals.isChecked() and not self.page_spec():
            valid = False
        self.apply.setEnabled(not valid)
        self.generate.setEnabled(bool(n and valid and not self.task))
        self.enqueue.setEnabled(bool(n and valid))

    def preview_voice(self):
        text = self.sample.toPlainText().strip()
        if not 1 <= len(text) <= 500:
            return self.message("Enter 1–500 characters for the preview.", True)
        path = Path(self.temp.name) / f"{uuid4().hex}.wav"
        options = self.options()
        self.save_settings()
        self.start("Preparing voice… First use may download weights.", self.worker.run,
                   options["engine_name"], preview, options, text, path)

    def convert(self):
        options = self.render_options()
        if options is not None:
            self.save_settings()
            self.start("Preparing book…", self.worker.run, options["engine_name"], render, self.book,
                       Path(self.output.text().strip()).expanduser(), options)

    def render_options(self):
        if not self.output.text().strip():
            return self.message("Choose an output folder.", True)
        fmt = self.format.currentData()
        options = dict(self.options(), chapter_spec=",".join(self.selected()), pdf_pages=self.applied_pages,
                       flexible_chunks=self.flexible.isChecked(), max_chunk_chars=self.chunk.value(),
                       output_format=fmt, bitrate=self.quality.currentData(), layout=self.files.currentData(),
                       chapter_gap=self.gap.value(), master=self.master.isChecked(), runs=True,
                       subtitles=self.subtitles.currentData(), subtitle_format=self.subtitle_format.currentData(),
                       tags=dict(title=self.book_title.text().strip(), author=self.author.text().strip(),
                                 narrator=self.narrator_name.text().strip()),
                       cover=self.cover if FORMATS[fmt].cover else None)
        return options

    # Models and offline work
    def show_models(self):
        if self.models_dialog is None:
            self.models_dialog = ModelsDialog(self)
        self.models_dialog.refresh()
        self.models_dialog.show()

    def set_offline(self, on):
        catalog.set_offline(on)
        self.settings.setValue("offline", on)
        for widget in (self.offline_action, self.models_dialog and self.models_dialog.offline):
            if widget is not None and widget.isChecked() != on:
                widget.blockSignals(True)
                widget.setChecked(on)
                widget.blockSignals(False)
        if self.task:
            self.restart_worker = True  # The narrator process reads the setting when it starts.
        else:
            self.worker.stop()
        if self.models_dialog is not None:
            self.models_dialog.refresh()
        self.message("Working offline: only downloaded models are used." if on else "Online: models download when needed.")

    def download_model(self, model):
        if catalog.offline():
            return self.message("Switch off offline work to download.", True)
        self.download_name = model.name
        self.start(f"Preparing to download {model.name}…", self.worker.run, "download", download, model.repo, model.files)
        if self.models_dialog is not None:
            self.models_dialog.refresh()

    def delete_model(self, model):
        if self.task:
            return
        if QMessageBox.question(self, "Delete model", f"Delete {model.name} from this computer? "
                                "It downloads again when needed.") == QMessageBox.StandardButton.Yes:
            self.worker.stop()  # A loaded model may hold its files open.
            catalog.delete(model)
            self.models_dialog and self.models_dialog.refresh()
            self.message(f"Deleted {model.name}.")

    # The book queue
    def show_queue(self):
        if self.queue_dialog is None:
            self.queue_dialog = QueueDialog(self)
        self.queue_dialog.refresh()
        self.queue_dialog.show()
        self.queue_dialog.raise_()

    def queue_changed(self, save=True):
        if save:
            try:
                save_queue(self.queue)
            except OSError as exc:
                self.message(f"Cannot save the queue: {exc}", True)
        waiting = sum(item.status == "waiting" for item in self.queue)
        self.queue_button.setText(f"Queue · {waiting}" if waiting else "Queue")
        if self.queue_dialog is not None:
            self.queue_dialog.refresh()

    def queue_entry(self, book, options, title):
        item = QueueItem(str(book), str(Path(self.output.text().strip()).expanduser()), options, title)
        self.queue.append(item)
        if self.queue_running:
            self.queue_run.append(item.id)
        return item

    def add_to_queue(self):
        options = self.render_options()
        if options is None or not self.book:
            return
        item = self.queue_entry(self.book, options, self.book_title.text().strip() or self.title.text())
        self.queue_changed()
        self.message(f"Added “{item.title}” to the queue. Open the queue to start it.")

    def choose_queue_books(self):
        extensions = " ".join("*" + x for x in sorted(get_available_formats()))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add books to queue", "", f"Books ({extensions})")
        self.add_files_to_queue([Path(path) for path in paths])

    def add_files_to_queue(self, paths):
        options = self.render_options()
        if options is None or not paths:
            return
        # Every chapter, and the book's own title, author and cover.
        options.update(chapter_spec="", pdf_pages="", cover=None, tags={"narrator": options["tags"]["narrator"]})
        for path in paths:
            self.queue_entry(path, dict(options), path.stem.replace("_", " "))
        self.queue_changed()
        self.message(f"Added {len(paths)} book(s) to the queue with the current settings.")
        self.show_queue()

    def find_items(self, ids):
        return [item for item in self.queue if item.id in ids]

    def apply_settings_to(self, ids):
        options = self.render_options()
        if options is None:
            return
        for item in self.find_items(ids):
            if item is not self.queue_item:
                item.options = {**options, **{k: item.options.get(k) for k in BOOK_OPTIONS}}
                item.root = str(Path(self.output.text().strip()).expanduser())
                item.status, item.message = "waiting", "New settings"
        self.queue_changed()

    def requeue(self, ids):
        for item in self.find_items(ids):
            if item is not self.queue_item:
                item.status, item.message = "waiting", ""
                if self.queue_running:
                    self.queue_run.append(item.id)
        self.queue_changed()

    def move_in_queue(self, ids, step):
        order = list(self.queue) if step < 0 else list(reversed(self.queue))
        for i, item in enumerate(order):
            if item.id in ids and i and order[i - 1].id not in ids:
                order[i - 1], order[i] = order[i], order[i - 1]
        self.queue = order if step < 0 else list(reversed(order))
        self.queue_changed()

    def remove_from_queue(self, ids):
        self.queue = [item for item in self.queue if item.id not in ids or item is self.queue_item]
        self.queue_changed()

    def clear_finished(self):
        self.queue = [item for item in self.queue if item.status != "done"]
        self.queue_changed()

    def open_queue_folder(self, item_id):
        for item in self.find_items([item_id]):
            folder = Path(item.folder or item.root)
            if folder.exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def toggle_queue(self):
        if self.queue_running:
            self.cancel()  # The book stops at once and keeps its finished chapters.
        elif self.task:
            self.message("Wait for the current job to finish, then start the queue.", True)
        elif not any(item.status in ("waiting", "stopped") for item in self.queue):
            self.message("No books are waiting in the queue.", True)
        else:
            for item in self.queue:  # Stopped books continue from their finished chapters.
                if item.status == "stopped":
                    item.status, item.message = "waiting", ""
            self.queue_running = True
            self.queue_run = [item.id for item in self.queue if item.status == "waiting"]
            self.run_next()

    def run_next(self):
        item = next((i for i in self.queue if i.status == "waiting"), None) if self.queue_running else None
        if item is None:
            if self.queue_running:
                done = [i for i in self.find_items(self.queue_run)]
                failed = sum(i.status == "failed" for i in done)
                self.message(f"Queue finished: {len(done) - failed} book(s) done" + (f", {failed} failed." if failed else "."),
                             bool(failed))
            self.queue_running, self.queue_item = False, None
            return self.queue_changed()
        if item.id not in self.queue_run:
            self.queue_run.append(item.id)
        item.status, item.message = "running", ""
        self.queue_item = item
        self.queue_changed()
        book, root, options = item.render_args()
        self.start(f"{self.queue_label()}Preparing “{item.title}”…", self.worker.run,
                   options["engine_name"], render, book, root, options)

    def queue_label(self):
        if not self.queue_item:
            return ""
        return f"Queue {self.queue_run.index(self.queue_item.id) + 1}/{len(self.queue_run)}   ·   "

    def queue_event(self, event):
        """Track the running queue book through the job's events."""
        item, kind = self.queue_item, event["type"]
        if item.status != "running":  # A late Stop must not undo a book that already finished.
            return
        if kind == "start":
            item.folder = event["output_dir"]
        elif kind == "segment_done" and self.chars_total:
            item.message = f"{100 * self.chars_done // self.chars_total}%"
        elif kind == "complete":
            item.status, item.message = "done", f"{event['chapters_generated']} chapter(s)"
        elif kind == "error":
            item.status, item.message = "failed", event["message"]
        elif kind == "stopped":
            item.status, item.message = "stopped", "Continues from its finished chapters"
            self.queue_running = False
        else:
            return
        self.queue_changed(save=kind != "segment_done")

    def message(self, text, error=False):
        self.status.setText(text)
        self.status.setObjectName("error" if error else "subtle")
        self.status.style().polish(self.status)

    def start(self, message, work, *args):
        if self.task:
            return
        self.player.stop()
        self.controls.setEnabled(False)
        self.generate.setEnabled(False)
        self.stop.show()
        self.message(message)
        self.progress.show()
        self.progress.reset()
        self.progress.setRange(0, 0)
        self.task = Task(work, *args)
        self.task.update.connect(self.receive)
        self.task.finished.connect(self.finished)
        self.task.start()

    def cancel(self):
        if self.task:
            self.task.requestInterruption()
            if self.task.work == self.worker.run:
                self.worker.kill()
            self.message("Stopping…")

    def finished(self):
        self.task.deleteLater()
        self.task = None
        self.controls.setEnabled(True)
        self.stop.hide()
        self.progress.hide()
        self.progress.setRange(0, 1000)
        self.selection_changed()
        if self.restart_worker:
            self.restart_worker = False
            self.worker.stop()
        if self.models_dialog is not None:
            self.models_dialog.refresh()
        if self.queue_item is not None:
            if self.queue_item.status == "running":  # Ended without a verdict, e.g. the narrator process died.
                self.queue_item.status, self.queue_item.message = "failed", self.status.text()
            self.queue_item = None
            self.queue_changed()
            if self.queue_running and not self.closing:
                QTimer.singleShot(0, self.run_next)
        if self.closing:
            self.close()

    def receive(self, event):
        self.handle(event)
        if self.queue_item is not None:  # In order, before the job's finished signal can arrive.
            self.queue_event(event)

    def handle(self, event):
        kind = event["type"]
        if kind == "book":
            self.book, self.applied_pages = event["path"], event["pages"]
            total = event["page_count"]
            unit = "PDF pages" if event["page_kind"] == "PDF" else "virtual pages · 1,800 characters each"
            self.page_info.setText(f"{total} {unit}   ·   Applied {self.applied_pages or 'all'}")
            self.first_page.setMaximum(total)
            self.last_page.setMaximum(total)
            if not self.applied_pages:
                self.reset_pages()
            self.title.setText(event["title"])
            self.title.setToolTip(str(self.book))
            if self.original_book:  # An edited copy: the book's own details still apply, also on page changes.
                title, author, cover = self.book_title.text(), self.author.text(), self.cover
                self.title.setText(f"{title}  ·  edited")
            else:
                title, author, cover = event["title"], event.get("author", ""), event.get("cover")
            self.book_title.setText(title)
            self.author.setText(author)
            self.set_cover(cover)
            self.original_button.setVisible(bool(self.original_book))
            self.loaded.show()
            self.empty.hide()
            self.chapters.clear()
            for index, title, words in event["chapters"]:
                item = QListWidgetItem(f"{title}   ·   {words:,} words")
                item.setData(Qt.ItemDataRole.UserRole, index)
                item.setCheckState(Qt.CheckState.Checked)
                self.chapters.addItem(item)
            self.message("Choose chapters and preview your narrator.")
        elif kind == "preview":
            self.message("Preview ready." + ("  Like it? Save voice keeps it for the whole book." if event.get("voice_clip") else ""))
            self.add_track(f"Voice preview · {self.engine.currentText()}", event["path"], True)
            self.voice_clip, self.voice_text = event.get("voice_clip"), event.get("voice_text")
            self.save_voice_button.setEnabled(bool(self.voice_clip))
        elif kind == "start":
            self.folder = Path(event["output_dir"])
            self.open_folder.setEnabled(True)
            self.open_folder_action.setEnabled(True)
            self.chars_total, self.chars_done, self.clock_start, self.segment_chars = event.get("total_chars", 0), 0, None, 0
            reused = event.get("cached_chapters", 0)
            self.message((f"Resuming: {reused} chapter(s) already narrated.  " if reused else "")
                         + "Loading narrator… First use may download weights.")
        elif kind in {"segment_start", "segment_done"}:
            n, count = event["segment_index"], event["total_segments"]
            pos, total = event["chapter_position"], event["total_chapters"]
            if kind == "segment_start":
                self.clock_start = self.clock_start or monotonic()  # From the first sentence, not the model load.
                self.segment_chars = event["segment_chars"]
            else:
                self.chars_done += self.segment_chars
            self.progress.setRange(0, 1000)
            if self.chars_total:
                self.progress.setValue(int(1000 * self.chars_done / self.chars_total))
            else:
                self.progress.setValue(int(1000 * (pos - 1 + (n - (kind == "segment_start")) / count) / total))
            self.message(f"{self.queue_label()}Chapter {pos}/{total}   ·   Segment {n}/{count}   ·   "
                         f"{event['chapter_title']}{self.eta()}")
        elif kind == "chapter_done":
            if event.get("file"):
                self.add_track(event["chapter_title"], self.folder / event["file"])
                if event["chapter_position"] == 1 and not self.player.isPlaying():
                    self.player.setSource(QUrl())
                    self.tracks.setCurrentIndex(self.tracks.count() - 1)
        elif kind == "download":
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(1000 * event["done"] / event["total"]) if event["total"] else 0)
            self.message(f"Downloading {self.download_name}   ·   {megabytes(event['done'])} of {megabytes(event['total'])}")
        elif kind == "downloaded":
            self.message(f"Downloaded {self.download_name}. It now works offline.")
        elif kind == "book_start":
            self.progress.setRange(0, 0)
            self.message("Packaging the audiobook file… This can take a few minutes for a long book.")
        elif kind == "book_done":
            self.add_track(f"Audiobook · {event['file']}", self.folder / event["file"])
        elif kind == "complete":
            self.progress.setRange(0, 1000)
            self.progress.setValue(1000)
            self.message(f"Saved {event['chapters_generated']} chapter(s) in {self.folder}")
        elif kind == "stopped":
            self.message("Stopped. Finished chapters are kept; Create audiobook with the same voice continues from here.")
        elif kind in {"error", "warning"}:
            self.message(event["message"], kind == "error")

    def eta(self):
        if not (self.clock_start and self.chars_done and self.chars_total > self.chars_done):
            return ""
        left = (monotonic() - self.clock_start) / self.chars_done * (self.chars_total - self.chars_done)
        hours, minutes = divmod(round(left / 60), 60)
        return f"   ·   ≈ {hours} h {minutes} min left" if hours else f"   ·   ≈ {max(minutes, 1)} min left"

    def closeEvent(self, event):
        if self.task:
            self.closing = True
            self.cancel()
            event.ignore()
            return
        self.save_settings()
        self.player.setSource(QUrl())
        self.worker.stop()
        self.temp.cleanup()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    studio = Studio()
    studio.show()
    if len(sys.argv) > 1:
        studio.read_book(Path(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
