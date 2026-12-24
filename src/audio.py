"""Bounded-memory chapter export with a single peak level per chapter."""
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import wave

import numpy as np

PAUSE = 0.35  # Seconds of silence between chunks.


class ChapterWriter:
    def __init__(self):
        self.raw = TemporaryFile()
        self.rate = 0
        self.peak = 0.0
        self.frames = 0

    def close(self):
        self.raw.close()

    def append(self, audio, rate):
        """Add audio after a short pause. Returns where it sits in the chapter, in seconds."""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not samples.size or not np.isfinite(samples).all() or rate <= 0:
            raise ValueError("The engine returned empty or invalid audio.")
        if self.rate:
            if rate != self.rate:
                raise ValueError("Sample rate changed within a chapter.")
            pause = int(rate * PAUSE)
            self.raw.write(bytes(pause * 4))
            self.frames += pause
        self.rate = rate
        self.peak = max(self.peak, float(np.max(np.abs(samples))))
        self.raw.write(samples.tobytes())
        self.frames += samples.size
        return (self.frames - samples.size) / rate, self.frames / rate

    def export(self, target: Path, bitrate: int | None = None, master: bool = False):
        """Write the chapter to target, in the format its suffix names."""
        from .export import encode

        gain = 0.95 * 32767 / self.peak if self.peak > 1e-9 else 32767
        self.raw.seek(0)
        with TemporaryDirectory(dir=target.parent) as tmp:
            wav = Path(tmp) / "chapter.wav"
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, self.rate, 0, "NONE", ""))
                while block := self.raw.read(1024 * 1024):
                    pcm = (np.frombuffer(block, np.float32) * gain).astype("<i2")
                    stream.writeframesraw(pcm.tobytes())
            if target.suffix == ".wav" and not master:
                wav.replace(target)
            else:
                encode(wav, target, target.suffix[1:], bitrate, master=master)
