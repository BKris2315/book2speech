from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from src import omni, zonos
from src.narrator import Narrator
from src.reference import VoiceReference
from src.tts_engines import ZONOS_VOICES, cached_snapshot, list_engine_voices


def recording(seconds=2, rate=16000, transcript=""):
    import soundfile as sf

    clip = BytesIO()
    sf.write(clip, np.sin(np.arange(seconds * rate) / 20) * .3, rate, format="WAV")
    return VoiceReference.read(BytesIO(clip.getvalue()), transcript)


class Inputs(dict):
    def to(self, *args, **kwargs):
        return self


@unittest.skipUnless(torch, "needs torch")
class ZonosTests(unittest.TestCase):
    """The adapter around a fake model: 5 prompt tokens, then `self.lengths` new ones per attempt."""

    def setUp(self):
        zonos.encoded_clips.clear()
        self.addCleanup(zonos.encoded_clips.clear)
        self.lengths = [20]
        self.model = Mock(device="cpu")
        self.model.generate.side_effect = self.generate
        self.processor = MagicMock()
        self.processor.apply_chat_template.return_value = Inputs(input_ids=torch.zeros(1, 5))
        self.processor.decode.return_value = [torch.ones(441)]
        self.processor.audio_tokenizer.config.sampling_rate = 44100
        self.encode = Mock(return_value="clip codes")
        transformers = SimpleNamespace(AutoProcessor=Mock())
        transformers.AutoProcessor.from_pretrained.return_value = self.processor
        for patcher in (patch.object(zonos, "load_model", return_value=(self.model, "/model")),
                        patch.dict("sys.modules", transformers=transformers),
                        patch.object(zonos.ZonosEngine, "encode", self.encode),
                        patch.object(zonos.ZonosEngine, "built_in", staticmethod(lambda path, voice: voice))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def generate(self, input_ids, max_new_tokens, **kwargs):
        new = self.lengths.pop(0) if len(self.lengths) > 1 else self.lengths[0]
        return SimpleNamespace(audio_sequences=None, sequences=torch.zeros(1, 5 + min(new, max_new_tokens)))

    def engine(self, voice="", speed=1.0, reference=None):
        return zonos.ZonosEngine(None, voice, "hu", speed, None, reference)

    def request(self):
        return self.processor.apply_chat_template.call_args.kwargs["processor_kwargs"]

    def test_built_in_voice(self):
        audio, rate = self.engine("Imogen").synthesize("Szia.")
        self.assertEqual((audio.shape, rate), ((441,), 44100))
        self.assertEqual(self.request(), {"language": "hu", "speaker_audio_codes": ["Imogen"]})
        self.assertEqual(self.engine().codes, ZONOS_VOICES[0]["id"])

    def test_encoder_leaves_before_the_codec_moves_to_the_gpu(self):
        codec = self.processor.audio_tokenizer
        codec.to.side_effect = lambda device: self.assertIsNone(codec.encoder)
        self.engine()
        codec.to.assert_called_once_with("cpu")

    def test_clone_is_encoded_once_across_settings(self):
        ref = recording(transcript="x" * 20)  # 10 bytes a second.
        engine = self.engine(reference=ref)
        self.assertIsNone(engine.rate)
        self.assertEqual(engine.voice_sample[2], "x" * 20)
        self.engine(speed=.8, reference=ref).synthesize("Szia.")
        self.assertAlmostEqual(self.request()["condition_values"]["speaking_rate"], 8)
        self.assertEqual(self.request()["speaker_audio_codes"], ["clip codes"])
        self.encode.assert_called_once()
        self.assertIsNone(self.engine(reference=recording(3)).voice_sample)  # No transcript to save.
        self.assertEqual(self.encode.call_count, 2)
        self.assertEqual(len(zonos.encoded_clips), 1)

    def test_retries_a_reading_that_never_ends(self):
        self.lengths = [10**6, 20]
        self.engine().synthesize("Szia.")
        self.assertEqual(self.model.generate.call_count, 2)
        self.lengths = [10**6]
        with self.assertRaisesRegex(RuntimeError, "could not finish"):
            self.engine().synthesize("Szia.")
        self.assertEqual(self.model.generate.call_count, 2 + zonos.ATTEMPTS)

    def test_rejects_bad_speed(self):
        with self.assertRaisesRegex(ValueError, "positive speed"):
            self.engine(speed=0)


class WiringTests(unittest.TestCase):
    def test_voices(self):
        self.assertEqual(list_engine_voices("zonos"), ZONOS_VOICES)

    def test_cached_snapshot_names_its_files(self):
        with patch("huggingface_hub.snapshot_download", return_value="/cache") as download:
            cached_snapshot("a/b", ("x.json",))
            download.assert_called_with("a/b", local_files_only=True, allow_patterns=["x.json"])
            cached_snapshot("a/b")
            download.assert_called_with("a/b", local_files_only=True)

    def test_narrator_keeps_weights_only_within_an_engine(self):
        with patch("src.narrator.create_engine") as create, patch.object(omni, "load_model") as first, \
                patch.object(zonos, "load_model") as second:
            narrator = Narrator()
            narrator("zonos", voice="Rupert")
            narrator("zonos", voice="Imogen")
            second.cache_clear.assert_not_called()
            narrator("omnivoice", style_prompt="male")
            second.cache_clear.assert_called_once()
            first.cache_clear.reset_mock()
            narrator("zonos", voice="Rupert")
            first.cache_clear.assert_called_once()
        self.assertEqual(create.call_args.kwargs["model_name"], zonos.MODEL)


if __name__ == "__main__":
    unittest.main()
