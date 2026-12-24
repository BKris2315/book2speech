from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from src import convert, preprocess, web
from src.formats import load_book
from src.pipeline import convert_book_stream
from src.selection import page_ranges


class BookTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "sample.txt"
        self.source.write_text("# A folyó\n\nÁrvíztűrő tükörfúrógép.\n\n# Later\n\nA second chapter.", encoding="utf-8")

    def test_intervals(self):
        self.assertEqual(page_ranges("5, 2–3, 3-4, 8-", 10), [(2, 5), (8, 10)])
        for value in ["0", "6-2", "1,45", "2--", "3,,4", "1.5"]:
            with self.assertRaises(ValueError):
                page_ranges(value, 10)

    def test_native_round_trip(self):
        expected = load_book(self.source).chapters
        for ext in ["txt", "md", "html", "docx", "epub"]:
            with self.subTest(ext=ext):
                dest = self.root / ("converted." + ext)
                convert.write_book(load_book(self.source), dest)
                self.assertEqual(load_book(dest).chapters, expected)
                with self.assertRaises(ValueError):
                    convert.write_book(load_book(self.source), dest)

    def test_epub_title_author_and_cover(self):
        from ebooklib import epub

        image = b"\xff\xd8\xff\xe0 cover image bytes"

        def build(name, cover):
            doc = epub.EpubBook()
            doc.set_identifier(name)
            doc.set_title("Az Idő Kereke")
            doc.set_language("hu")
            doc.add_author("Robert Jordan")
            chapter = epub.EpubHtml(title="Egy", file_name="egy.xhtml")
            chapter.content = "<h1>Egy</h1><p>Forog az Idő Kereke.</p>"
            doc.add_item(chapter)
            if cover == "cover item":
                doc.set_cover("cover.jpg", image)
            elif cover == "OPF cover meta":  # EPUB 2: <meta name="cover" content="image id"/>
                doc.add_item(epub.EpubImage(uid="front", file_name="images/front.jpg",
                                            media_type="image/jpeg", content=image))
                doc.add_metadata(None, "meta", "", {"name": "cover", "content": "front"})
            elif cover == "image name":
                doc.add_item(epub.EpubImage(uid="pic", file_name="images/Cover-Art.jpg",
                                            media_type="image/jpeg", content=image))
            elif cover == "other image":
                doc.add_item(epub.EpubImage(uid="pic", file_name="images/map.jpg",
                                            media_type="image/jpeg", content=b"map"))
            doc.spine = [chapter]
            doc.add_item(epub.EpubNcx())
            doc.add_item(epub.EpubNav())
            path = self.root / f"{name}.epub"
            epub.write_epub(str(path), doc)
            return path

        for number, (cover, expected) in enumerate([("cover item", image), ("OPF cover meta", image),
                                                    ("image name", image), ("other image", None),
                                                    ("none", None)]):
            with self.subTest(cover):
                book = load_book(build(f"book{number}", cover))
                self.assertEqual((book.title, book.author), ("Az Idő Kereke", "Robert Jordan"))
                self.assertEqual(book.cover, expected)
                self.assertEqual([ch.title for ch in book.chapters], ["Egy"])

    def test_custom_headings_and_preprocessing(self):
        self.source.write_text("Scene 1\nMulti-\nline.\n\nScene 2\nTwo\nlines.", encoding="utf-8")
        args = [str(self.source), "--chapter-pattern", "^Scene [0-9]+$", "--join-lines"]
        out = self.root / "sample-prepared"
        with redirect_stdout(StringIO()):
            preprocess.main(args + ["--list"])
            self.assertFalse(out.exists())
            preprocess.main(args)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(len(manifest["chapters"]), 2)
        self.assertEqual((out / manifest["chapters"][0]["file"]).read_text().strip(), "Multiline.")
        chapters = load_book(out / "book.txt").chapters
        self.assertEqual(chapters[1].title, "Scene 2")
        self.assertEqual(chapters[1].text, "Two lines.")

    def test_virtual_pages_retain_chapters(self):
        self.source.write_text("# Start\n" + "a" * 1800 + "end.\n# Next\n" + "b" * 1800, encoding="utf-8")
        book = load_book(self.source, "2")
        self.assertEqual(book.page_count, 3)
        self.assertEqual([ch.title for ch in book.chapters], ["Start", "Next"])
        self.assertEqual(book.chapters[0].text, "end.")
        self.assertEqual(book.chapters[1].index, 2)
        self.assertEqual(load_book(self.source, "1-3").chapters, load_book(self.source).chapters)

    def test_pdf_extracts_only_requested_pages_and_audio(self):
        pdf = self.root / "test.pdf"
        pages = [Mock() for _ in range(5)]
        for i, page in enumerate(pages, 1):
            page.extract_text.return_value = f"Page number {i}."
        engine = Mock()
        engine.synthesize.return_value = (np.zeros(200), 24000)
        with patch("pypdf.PdfReader", return_value=Mock(pages=pages)):
            events = list(convert_book_stream(pdf, self.root, "kokoro", "", pdf_pages="2-3,5",
                                              engine_factory=Mock(return_value=engine)))
        self.assertEqual([p.extract_text.call_count for p in pages], [0, 1, 1, 0, 1])
        self.assertEqual([call.args[0] for call in engine.synthesize.call_args_list],
                         ["Page number 2.\n\nPage number 3.", "Page number 5."])
        manifest = json.loads(Path(events[-1]["manifest_path"]).read_text())
        self.assertEqual(manifest["page_count"], 5)
        self.assertEqual(manifest["pdf_page_selection"], "2-3,5")

    def test_web_intervals(self):
        files = {"book": ("test.txt", b"a" * 1800 + b"b" * 1800 + b"c" * 45)}
        with TestClient(web.app, headers={"X-Studio":"1"}) as client:
            response = client.post("/inspect", files=files, data={"pages":"1,3"})
            self.assertEqual(response.json()["page_count"], 3)
            self.assertEqual(len(response.json()["chapters"]), 2)
            self.assertEqual(client.post("/inspect", files=files, data={"pages":"1,4"}).status_code, 400)
