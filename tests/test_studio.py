from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np

from src import web
from src.audio import ChapterWriter
from src.chaptering import split_for_tts, split_into_chapters
from src.omni import MODEL, SAMPLES, fast_half, load_model
from src.pipeline import convert_book_stream
from src.tts_engines import create_engine, engine_import_error

BOOK = "Első fejezet\nÁrvíztűrő tükörfúrógép.\n\nII. FEJEZET\nŐsz van.\n3. fejezet\nHó esik."


class StudioTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.engine = Mock()
        self.engine.synthesize.return_value = (np.zeros(2400), 24000)

    def test_hungarian_and_long_words(self):
        self.assertEqual([x[0] for x in split_into_chapters(BOOK)],
                         ["Első fejezet", "II. FEJEZET", "3. fejezet"])
        for size in (1, 2, 8, 24, 900):
            chunks = split_for_tts(BOOK, size)
            self.assertTrue(all(0 < len(c) <= size for c in chunks))
            self.assertEqual(''.join(''.join(chunks).split()), ''.join(BOOK.split()))
        with self.assertRaises(ValueError):
            split_for_tts(BOOK, 0)

    def test_opening_is_preserved(self):
        sections = split_into_chapters("A történet kezdete.\n" + BOOK)
        self.assertEqual(sections[0][1], "A történet kezdete.")
        self.assertEqual(len(sections), 4)

    def test_kokoro_profile(self):
        with patch("src.tts_engines.find_spec", side_effect=lambda name: True if name == "kokoro" else None):
            self.assertEqual(web.config()["engine"], "kokoro")

    def test_cli_options(self):
        from src.cli import main
        args = ["book2speech", __file__, "--language", "hu", "--steps", "16", "--style", "male"]
        with patch.object(sys, "argv", args), patch("src.cli.convert_book") as convert:
            main()
        self.assertEqual(convert.call_args.kwargs["engine_name"], "omnivoice")
        self.assertEqual(convert.call_args.kwargs["language"], "hu")
        self.assertEqual(convert.call_args.kwargs["steps"], 16)
        self.assertEqual(convert.call_args.kwargs["style_prompt"], "male")

    def test_hidden_tokenizer_import_failure(self):
        exc = ModuleNotFoundError("Could not import HiggsAudioV2TokenizerModel")
        exc.__cause__ = RuntimeError("operator torchvision::nms does not exist")
        error = str(engine_import_error("omnivoice", exc))
        self.assertIn("torchvision::nms", error)
        self.assertNotIn("Install book2speech", error)

    def test_missing_engine(self):
        exc = ModuleNotFoundError("No module named omnivoice", name="omnivoice")
        self.assertIn("book2speech[omnivoice]", str(engine_import_error("omnivoice", exc)))

    def test_omnivoice_adapter(self):
        torch = MagicMock()  # Supports `with torch.inference_mode():`.
        torch.cuda.is_available.return_value = False
        package = Mock()
        model = package.OmniVoice.from_pretrained.return_value
        model.sampling_rate = 24000
        model.generate.return_value = [np.zeros(24000)]
        load_model.cache_clear()
        self.addCleanup(load_model.cache_clear)
        with patch.dict(sys.modules, torch=torch, omnivoice=package), \
                patch("src.omni.cached_snapshot", return_value=None):
            engine = create_engine("omnivoice", "female, low pitch", language="hu", steps=16, speed=1.1)
            engine.synthesize("Jó reggelt!")
            engine.synthesize("Második mondat.")
            create_engine("omnivoice", "male")
        package.OmniVoice.from_pretrained.assert_called_once_with(MODEL, device_map="cpu", dtype=torch.float32, asr_device="cpu")
        self.assertEqual(model.generate.call_args_list[0].kwargs["instruct"], "female, low pitch")
        self.assertEqual(model.create_voice_clone_prompt.call_args.kwargs["ref_text"], SAMPLES["hu"])
        model.create_voice_clone_prompt.assert_called_once()
        model.generate.assert_called_with(text="Második mondat.", language="hu", speed=1.1,
                                          num_step=16, voice_clone_prompt=model.create_voice_clone_prompt.return_value)

    def test_omnivoice_loads_cached_snapshot(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        package = Mock()
        load_model.cache_clear()
        self.addCleanup(load_model.cache_clear)
        with patch.dict(sys.modules, torch=torch, omnivoice=package), \
                patch("src.omni.cached_snapshot", return_value="/cache/omnivoice") as cached:
            load_model(MODEL, None)
        cached.assert_called_once_with(MODEL)
        package.OmniVoice.from_pretrained.assert_called_once_with(
            "/cache/omnivoice", device_map="cpu", dtype=torch.float32, asr_device="cpu")

    def test_fast_half(self):
        for capability, name, expected in [((6, 1), "NVIDIA GeForce GTX 1080 Ti", False),
                                           ((7, 5), "NVIDIA GeForce GTX 1660 SUPER", False),
                                           ((7, 0), "Tesla V100-SXM2-16GB", True),
                                           ((7, 5), "NVIDIA GeForce RTX 2080", True),
                                           ((8, 6), "NVIDIA GeForce RTX 3090", True)]:
            with self.subTest(name):
                torch = Mock()
                torch.cuda.get_device_capability.return_value = capability
                torch.cuda.get_device_name.return_value = name
                self.assertEqual(fast_half(torch, "cuda:0"), expected)
                torch.cuda.get_device_capability.assert_called_with("cuda:0")

    def test_warns_once_per_chunk_limit_change(self):
        class Shrinking:
            def __init__(self, start, limits):
                self.limit, self.limits = start, iter(limits)

            def synthesize(self, text):
                self.limit = next(self.limits)
                return np.zeros(2400), 24000

        def note(limit):
            return f"Chunks reduced to {limit} characters to fit in GPU memory."

        book = self.folder / "book.txt"
        book.write_text(BOOK, encoding="utf-8")
        for name, engine, expected in [("shrinks twice", Shrinking(None, [80, 80, 50]), [note(80), note(50)]),
                                       ("already fitted", Shrinking(80, [80, 80, 80]), []),
                                       ("mock engine", self.engine, [])]:
            with self.subTest(name):
                events = list(convert_book_stream(book, self.folder / name, "omnivoice", "",
                                                  engine_factory=Mock(return_value=engine)))
                warnings = [e["message"] for e in events if e["type"] == "warning"]
                self.assertEqual(warnings, expected)
                if expected:
                    kinds = [e["type"] for e in events]
                    first = kinds.index("warning")
                    self.assertEqual(kinds[first - 1:first + 2], ["segment_start", "warning", "segment_done"])

    def test_interruption_preserves_finished_chapters(self):
        book = self.folder / "book.txt"
        book.write_text(BOOK, encoding="utf-8")
        with closing(convert_book_stream(book, self.folder, "omnivoice", "", engine_factory=Mock(return_value=self.engine))) as events:
            for event in events:
                if event["type"] == "segment_done" and event["chapter_position"] == 2:
                    break
        output = self.folder / "book"
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(len(manifest["chapters"]), 1)
        self.assertEqual(len(list(output.glob('*.wav'))), 1)

    def test_wav_pause_and_rate_check(self):
        path = self.folder / "chapter.wav"
        with closing(ChapterWriter()) as writer:
            writer.append(np.zeros(2400), 24000)
            writer.append(np.zeros(2400), 24000)
            with self.assertRaises(ValueError):
                writer.append(np.zeros(2400), 22050)
            writer.export(path)
        with wave.open(str(path)) as stream:
            self.assertEqual(stream.getnframes(), 4800 + 8400)
            self.assertEqual(stream.getframerate(), 24000)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg unavailable")
    def test_mp3(self):
        path = self.folder / "chapter.mp3"
        with closing(ChapterWriter()) as writer:
            writer.append(np.zeros(2400), 24000)
            writer.export(path)
        self.assertGreater(path.stat().st_size, 100)

    def test_web_workflow(self):
        files = {"book": ("book.txt", BOOK.encode())}
        options = dict(language="hu", chapter_spec="2", style_prompt="female")
        with TestClient(web.app, headers={"X-Studio":"1"}) as client, patch.object(web, "OUTPUT", self.folder), \
                patch.object(web, "narrator", web.Narrator()), patch("src.narrator.create_engine", return_value=self.engine) as create:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(len(client.post("/inspect", files=files).json()["chapters"]), 3)
            preview = client.post("/preview", json={"settings": options, "text":"Szia!"})
            self.assertEqual(preview.content[:4], b"RIFF")
            response = client.post("/render", files=files, data={"options":json.dumps(options)})
            events = list(map(json.loads, response.iter_lines()))
            self.assertEqual(events[-1]["type"], "complete", events)
            self.assertEqual(events[-2]["chapter_index"], 2)
            self.assertEqual(client.get(events[-2]["url"]).content[:4], b"RIFF")
            with ZipFile(BytesIO(client.get(events[-1]["url"]).content)) as archive:
                self.assertEqual(len(archive.namelist()), 2)
                self.assertEqual(json.loads(archive.read("manifest.json"))["language"], "hu")
            create.assert_called_once()
            self.assertFalse(web.busy.locked())
