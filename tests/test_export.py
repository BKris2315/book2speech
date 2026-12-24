import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from src.export import FORMATS, encode, ffmetadata, merge

FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CODECS = {"wav": "pcm_s16le", "flac": "flac", "mp3": "mp3", "opus": "opus", "m4b": "aac"}


def write(path, samples, rate=24000):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(pcm.tobytes())
    return path


def tone(path, seconds, amplitude=0.1, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    return write(path, amplitude * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t)), rate)


def frames(path):
    with wave.open(str(path)) as stream:
        return stream.getframerate(), np.frombuffer(stream.readframes(stream.getnframes()), "<i2")


def probe(path):
    done = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters",
                           "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def tags(info):
    """Format and audio stream tags, keys lowercased: containers spell them differently."""
    found = {k.lower(): v for k, v in info["format"].get("tags", {}).items()}
    for stream in info["streams"]:
        if stream["codec_type"] == "audio":
            found.update({k.lower(): v for k, v in stream.get("tags", {}).items()})
    return found


class MetadataTests(unittest.TestCase):
    def test_escaping_and_chapters(self):
        text = ffmetadata({"title": "a=b;c#d\\e\nf", "artist": ""}, [("Egy = 1", 0, 1500), ("Kettő", 1500, 2750)])
        self.assertEqual(text.splitlines(), [
            ";FFMETADATA1", "title=a\\=b\\;c\\#d\\\\e\\", "f",
            "[CHAPTER]", "TIMEBASE=1/1000", "START=0", "END=1500", "title=Egy \\= 1",
            "[CHAPTER]", "TIMEBASE=1/1000", "START=1500", "END=2750", "title=Kettő"])


class MergeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_marks_are_contiguous_and_gaps_silent(self):
        parts = [(title, write(self.root / f"{title}.wav", np.full(n, 0.5), 1000))
                 for title, n in [("A", 1000), ("B", 500), ("C", 250)]]
        marks = merge(parts, self.root / "book.wav", 0.5)
        self.assertEqual(marks, [("A", 0, 1500), ("B", 1500, 2500), ("C", 2500, 2750)])
        rate, pcm = frames(self.root / "book.wav")
        self.assertEqual((rate, pcm.size), (1000, 2750))
        speech = np.zeros(2750, bool)
        speech[0:1000] = speech[1500:2000] = speech[2500:2750] = True
        self.assertTrue((pcm[speech] != 0).all())
        self.assertTrue((pcm[~speech] == 0).all())

    def test_mixed_rates(self):
        parts = [("A", write(self.root / "a.wav", np.full(100, 0.5), 1000)),
                 ("B", write(self.root / "b.wav", np.full(100, 0.5), 2000))]
        with self.assertRaises(ValueError):
            merge(parts, self.root / "book.wav", 1)


class EncodeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = tone(self.root / "source.wav", 2)

    def test_plain_wav_is_a_copy_without_ffmpeg(self):
        with patch("shutil.which", return_value=None):
            encode(self.source, self.root / "out.wav")
            with self.assertRaisesRegex(RuntimeError, "ffmpeg"):
                encode(self.source, self.root / "out.mp3", "mp3")
        self.assertEqual((self.root / "out.wav").read_bytes(), self.source.read_bytes())
        self.assertFalse((self.root / "out.mp3").exists())

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_every_format(self):
        for fmt, spec in FORMATS.items():
            with self.subTest(fmt):
                target = self.root / f"out{spec.suffix}"
                encode(self.source, target, fmt, tags={"title": "Próba"})
                info = probe(target)
                audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
                self.assertEqual(audio[0]["codec_name"], CODECS[fmt])
                self.assertAlmostEqual(float(info["format"]["duration"]), 2, delta=0.1)

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_bitrate(self):
        target = self.root / "default.mp3"
        encode(self.source, target, "mp3")
        self.assertEqual(int(probe(target)["streams"][0]["bit_rate"]), FORMATS["mp3"].default * 1000)
        rng = np.random.default_rng(0)
        noise = write(self.root / "noise.wav", 0.3 * rng.standard_normal(24000 * 4))  # Narration is 24 kHz mono.
        for fmt in ("mp3", "m4b"):
            for rate in FORMATS[fmt].bitrates:  # Every offered rate is what the file really gets.
                with self.subTest(fmt=fmt, rate=rate):
                    target = self.root / f"{rate}{FORMATS[fmt].suffix}"
                    encode(noise, target, fmt, rate)
                    audio = [s for s in probe(target)["streams"] if s["codec_type"] == "audio"][0]
                    self.assertLess(abs(int(audio["bit_rate"]) / (rate * 1000) - 1), 0.15)
        sizes = []
        for rate in (min(FORMATS["opus"].bitrates), max(FORMATS["opus"].bitrates)):
            target = self.root / f"{rate}.opus"
            encode(noise, target, "opus", rate)
            sizes.append(target.stat().st_size)
        self.assertGreater(sizes[1], sizes[0] * 1.5)

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_tags_and_chapters(self):
        marks = [("Első; fejezet = #1", 0, 1200), ("Második", 1200, 2000)]
        for fmt in ("m4b", "mp3", "opus"):
            with self.subTest(fmt):
                target = self.root / f"book{FORMATS[fmt].suffix}"
                encode(self.source, target, fmt, tags={"title": "Az Idő Kereke", "artist": "Robert Jordan"},
                       chapters=marks)
                info = probe(target)
                self.assertEqual(tags(info)["title"], "Az Idő Kereke")
                self.assertEqual(tags(info)["artist"], "Robert Jordan")
                chapters = [(c["tags"]["title"], round(float(c["start_time"]), 2), round(float(c["end_time"]), 2))
                            for c in info["chapters"]]
                if fmt == "opus":  # Ogg ends the last chapter with the stream, Opus padding included.
                    end = chapters[-1][2]
                    self.assertTrue(2.0 <= end <= 2.02, end)
                    chapters[-1] = chapters[-1][:2] + (2.0,)
                self.assertEqual(chapters, [("Első; fejezet = #1", 0.0, 1.2), ("Második", 1.2, 2.0)])

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_cover(self):
        image = self.root / "cover.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1",
                        str(image)], check=True)
        for fmt, spec in FORMATS.items():
            with self.subTest(fmt):
                target = self.root / f"covered{spec.suffix}"
                encode(self.source, target, fmt, tags={"title": "Borító"}, cover=image.read_bytes())
                pictures = [s for s in probe(target)["streams"] if s["codec_type"] == "video"]
                if spec.cover:
                    self.assertEqual(len(pictures), 1)
                    self.assertEqual(pictures[0]["disposition"]["attached_pic"], 1)
                else:
                    self.assertEqual(pictures, [])

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_loudness_mastering(self):
        source = tone(self.root / "quiet.wav", 12, 0.05)
        target = self.root / "mastered.wav"
        encode(source, target, "wav", master=True)
        self.assertEqual(frames(target)[0], 24000)
        done = subprocess.run(["ffmpeg", "-nostdin", "-i", str(target), "-af", "loudnorm=print_format=json",
                               "-f", "null", "-"], capture_output=True, text=True, check=True)
        start = done.stderr.rindex("{")
        measured = json.loads(done.stderr[start:done.stderr.index("}", start) + 1])
        self.assertLess(abs(float(measured["input_i"]) + 18), 1)
        self.assertLessEqual(float(measured["input_tp"]), -2.5)

    @unittest.skipUnless(FFMPEG, "needs ffmpeg")
    def test_ffmpeg_failure_names_the_file(self):
        broken = self.root / "broken.wav"
        broken.write_bytes(b"not audio at all")
        with self.assertRaisesRegex(RuntimeError, "chapter.mp3"):
            encode(broken, self.root / "chapter.mp3", "mp3")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["broken.wav", "source.wav"])


if __name__ == "__main__":
    unittest.main()
