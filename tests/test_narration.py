from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from src import web
from src.chaptering import split_for_tts
from src.cli import main
from src.narrator import Narrator
from src.reference import VoiceReference
from src.tts_engines import create_engine


class SentenceTests(unittest.TestCase):
    def test_nearest_either_side_and_quotes(self):
        first = "Most este van."
        second = first + " „Hová mész?!”"
        text = second + " Aztán csend lett."
        self.assertEqual(split_for_tts(text, len(second) - 2, flexible=True)[0], second)
        self.assertEqual(split_for_tts(text, len(second) - 2)[0], first)
        self.assertEqual(split_for_tts(text, len(first) + 1, flexible=True)[0], first)

    def test_dialogue_and_abbreviation(self):
        sentence = "Dr. Kiss pl. 2.5 métert ment…"
        text = sentence + " Dr. Tóth megállt."
        self.assertEqual(split_for_tts(text, len(sentence) + 4)[0], sentence)

    def test_later_period_beats_paragraph_break(self):
        first = "A reggel hűvös volt.\n\nEsni kezdett."
        self.assertEqual(split_for_tts(first + " Ősz van.", len(first))[0], first)

    def test_long_sentence_and_limits(self):
        text = "Első szakasz, második szakasz " + "x" * 170 + " utolsó szó."
        self.assertEqual(split_for_tts(text, 18, flexible=True)[0], "Első szakasz,")
        for size in range(1, 60):
            for flexible in (False, True):
                parts = split_for_tts(text, size, flexible=flexible)
                self.assertEqual("".join("".join(parts).split()), "".join(text.split()))
                self.assertTrue(all(0 < len(p) <= size + flexible * (size // 5) for p in parts))


class ReferenceTests(unittest.TestCase):
    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            VoiceReference.read(BytesIO())
        with self.assertRaisesRegex(ValueError, "decode"):
            VoiceReference.read(BytesIO(b"not audio")).decode()
        for duration, error in [(0.5, "1–20"), (3, "silent"), (21, "1–20")]:
            data = BytesIO()
            sf.write(data, np.zeros((int(8000 * duration), 2)), 8000, format="WAV")
            data.seek(0)
            with self.assertRaisesRegex(ValueError, error):
                VoiceReference.read(data).decode()

    def test_reuses_prompt_and_invalidates_changed_sample(self):
        model = Mock(sampling_rate=24000)
        model.generate.return_value = [np.zeros(2400)]
        narrator = Narrator()
        with patch("src.omni.load_model", return_value=model), patch.dict(sys.modules, torch=MagicMock()), \
                patch.object(VoiceReference, "decode", return_value=(np.zeros(24000), 8000)):
            for data in (b"first", b"first", b"other"):
                ref = VoiceReference.read(BytesIO(data), "  Jó estét. ")
                engine = narrator("omnivoice", style_prompt="", reference=ref)
                engine.synthesize("Kezdődik.")
            self.assertEqual(model.create_voice_clone_prompt.call_count, 2)
            self.assertEqual(model.create_voice_clone_prompt.call_args.kwargs["ref_text"], "Jó estét.")
            self.assertEqual(model.generate.call_count, 3)
            for call in model.generate.call_args_list:
                self.assertEqual(call.kwargs["voice_clone_prompt"], model.create_voice_clone_prompt.return_value)
                self.assertNotIn("instruct", call.kwargs)
            narrator("omnivoice", style_prompt="", reference=VoiceReference.read(BytesIO(data)))
            self.assertIsNone(model.create_voice_clone_prompt.call_args.kwargs["ref_text"])

    def test_clone_prompt_runs_in_inference_mode(self):
        steps = []

        @contextmanager
        def inference_mode():
            steps.append("enter")
            yield
            steps.append("exit")

        torch = Mock(inference_mode=inference_mode)
        model = Mock(sampling_rate=24000)
        model.generate.side_effect = lambda **kwargs: steps.append("generate") or [np.zeros(2400)]
        model.create_voice_clone_prompt.side_effect = lambda **kwargs: steps.append("prompt") or "prompt"
        reference = VoiceReference.read(BytesIO(b"sample"), "Jó estét.")
        for name, style, ref in [("voice design", "female, low pitch", None), ("reference", "", reference)]:
            with self.subTest(name):
                steps.clear()
                with patch("src.omni.load_model", return_value=model), patch.dict(sys.modules, torch=torch), \
                        patch.object(VoiceReference, "decode", return_value=(np.zeros(24000), 8000)):
                    create_engine("omnivoice", style, language="hu", reference=ref).synthesize("Kezdődik.")
                start = steps.index("prompt")
                self.assertEqual(steps[start - 1:start + 2], ["enter", "prompt", "exit"])
                self.assertEqual(steps.count("prompt"), 1)
                self.assertEqual(model.create_voice_clone_prompt.call_args.kwargs["ref_audio"][0],
                                 torch.as_tensor.return_value)

    def test_reject_conflicting_settings(self):
        ref = VoiceReference.read(BytesIO(b"test"))
        with self.assertRaisesRegex(ValueError, "require OmniVoice"):
            create_engine("kokoro", "", reference=ref)
        with self.assertRaisesRegex(ValueError, "either voice design"):
            create_engine("omnivoice", "female", reference=ref)
        with self.assertRaisesRegex(ValueError, "or ZONOS"):
            create_engine("supertonic", "", reference=ref)

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "reader.wav"
            sample.write_bytes(b"fixture")
            argv = ["book2speech", __file__, "--ref-audio", str(sample), "--ref-text", "Hello.", "--flexible-chunks"]
            with patch.object(sys, "argv", argv), patch("src.cli.convert_book") as convert:
                main()
            self.assertEqual(convert.call_args.kwargs["reference"].transcript, "Hello.")
            self.assertTrue(convert.call_args.kwargs["flexible_chunks"])

    def test_web_sample_stays_out_of_export(self):
        engine = Mock()
        engine.synthesize.return_value = (np.zeros(2400), 24000)
        options = {"options": json.dumps({"language": "hu"}), "ref_text": "Private sample text."}
        files = {"sample": ("reader.wav", b"fixture")}
        with TestClient(web.app, headers={"X-Studio": "1"}) as client, TemporaryDirectory() as tmp, \
                patch.object(web, "OUTPUT", Path(tmp)), patch.object(web, "narrator", Narrator()), \
                patch("src.narrator.create_engine", return_value=engine) as create:
            result = client.post("/preview/reference", data=dict(options, text="Szia!"), files=files)
            self.assertEqual(result.content[:4], b"RIFF", result.content[:150])
            files["book"] = ("book.txt", "Első fejezet\nHó esik.\nMásodik fejezet\nEste van.".encode())
            result = client.post("/render", data=options, files=files)
            events = list(map(json.loads, result.iter_lines()))
            self.assertEqual(events[-1]["type"], "complete", events)
            create.assert_called_once()
            self.assertEqual(create.call_args.kwargs["reference"].data, b"fixture")
            with ZipFile(BytesIO(client.get(events[-1]["url"]).content)) as archive:
                self.assertEqual(len(archive.namelist()), 3)
                manifest = archive.read("manifest.json")
                self.assertNotIn(b"Private sample", manifest)
                self.assertNotIn(b"reader.wav", manifest)
                self.assertEqual(json.loads(manifest)["voice"], "reference")
