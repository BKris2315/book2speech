"""Small local voice samples. Never serialize recordings or transcripts to a manifest."""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np

MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class VoiceReference:
    data: bytes = field(repr=False)
    transcript: str | None = field(repr=False)

    @classmethod
    def read(cls, stream: BinaryIO, transcript: str = ""):
        data = stream.read(MAX_BYTES + 1)
        if not data or len(data) > MAX_BYTES:
            raise ValueError("Choose a nonempty voice sample up to 16 MiB.")
        return cls(data, transcript.strip() or None)

    @classmethod
    def from_path(cls, path: Path, transcript: str = ""):
        with path.open("rb") as stream:
            return cls.read(stream, transcript)

    def decode(self):
        import soundfile as sf

        try:
            with sf.SoundFile(BytesIO(self.data)) as clip:
                if clip.format not in {"WAV", "WAVEX", "FLAC", "MP3"}:
                    raise ValueError("Choose a WAV, FLAC or MP3 voice sample.")
                if clip.channels not in (1, 2) or not 8000 <= clip.samplerate <= 192000:
                    raise ValueError("Choose mono or stereo audio at 8–192 kHz.")
                rate = clip.samplerate
                if not rate <= len(clip) <= rate * 20:
                    raise ValueError("Use 1–20 seconds of speech. A clear 3–10 second clip works best.")
                audio = clip.read(rate * 20, dtype="float32", always_2d=True).mean(axis=1)
        except sf.SoundFileError as exc:
            raise ValueError("Cannot decode the voice sample. Try a PCM WAV recording.") from exc
        if len(audio) < rate or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
            raise ValueError("The voice sample is silent or invalid.")
        return audio, rate
