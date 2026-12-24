import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from src.voices import app_data, delete_voice, library, list_voices, save_voice, voice_files, write_wav


class VoiceLibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "voices"
        patcher = patch.dict(os.environ, BOOK2SPEECH_VOICES=str(self.folder))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.clip = self.root / "clip.wav"
        write_wav(self.clip, np.zeros(2400), 24000)

    def test_location(self):
        self.assertEqual(library(), self.folder)
        with patch.dict(os.environ, {"BOOK2SPEECH_DATA": str(self.root / "app")}):
            del os.environ["BOOK2SPEECH_VOICES"]
            self.assertEqual(app_data(), self.root / "app")
            self.assertEqual(library(), self.root / "app" / "voices")
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root / "data")}), patch("sys.platform", "linux"):
            del os.environ["BOOK2SPEECH_VOICES"]
            os.environ.pop("BOOK2SPEECH_DATA", None)
            self.assertEqual(app_data(), self.root / "data" / "book2speech")
            self.assertEqual(library(), self.root / "data" / "book2speech" / "voices")

    def test_save_list_and_delete(self):
        self.assertEqual(list_voices(), [])
        self.assertEqual(save_voice("bori", self.clip, "  Jó estét.  "), "bori")
        save_voice("Anna", self.clip, "Szia.")
        (self.folder / "orphan.wav").write_bytes(b"no transcript")
        (self.folder / "notes.txt").write_text("no clip")
        self.assertEqual(list_voices(), ["Anna", "bori"])
        clip, text = voice_files("bori")
        self.assertEqual(clip, self.folder / "bori.wav")
        self.assertEqual(clip.read_bytes(), self.clip.read_bytes())
        self.assertEqual(text, "Jó estét.")
        delete_voice("bori")
        self.assertEqual(list_voices(), ["Anna"])
        self.assertFalse((self.folder / "bori.txt").exists())
        delete_voice("never saved")

    def test_names_are_made_safe(self):
        for raw, expected in [('Kata: "meleg" <mesélő>?', "Kata meleg mesélő"),
                              ("../../etc/passwd", "etcpasswd"),
                              ("a\\b/c|d*e", "abcde"),
                              ("tab\tand\nnewline", "tabandnewline"),
                              ("  .hidden.  ", "hidden")]:
            with self.subTest(raw):
                self.assertEqual(save_voice(raw, self.clip, "Szia."), expected)
                self.assertTrue((self.folder / f"{expected}.wav").is_file())
        self.assertEqual({p.parent for p in self.root.rglob("*.wav") if p != self.clip}, {self.folder})

    def test_rejects_empty_name_or_transcript(self):
        for name, transcript, error in [("", "Szia.", "name"), (' ..?* ', "Szia.", "name"),
                                        ("Anna", "", "transcript"), ("Anna", "  \n", "transcript")]:
            with self.subTest(name=name, transcript=transcript):
                with self.assertRaisesRegex(ValueError, error):
                    save_voice(name, self.clip, transcript)
        self.assertEqual(list_voices(), [])

    def test_write_wav_clips(self):
        path = self.root / "loud.wav"
        write_wav(path, np.array([[0.5, 2.0], [-3.0, 0.0]]), 22050.0)
        with wave.open(str(path)) as stream:
            self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()), (1, 2, 22050))
            samples = np.frombuffer(stream.readframes(4), "<i2")
        np.testing.assert_array_equal(samples, [16383, 32767, -32767, 0])


if __name__ == "__main__":
    unittest.main()
