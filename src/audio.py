from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def normalize_audio(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    if audio.size == 0:
        return audio
    m = np.max(np.abs(audio))
    if m <= 1e-9:
        return audio
    return (audio / m) * peak


def join_segments(segments: list[np.ndarray], sample_rate: int, pause_seconds: float = 0.35) -> np.ndarray:
    if not segments:
        return np.array([], dtype=np.float32)

    pause = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)
    out: list[np.ndarray] = []
    for i, seg in enumerate(segments):
        out.append(seg.astype(np.float32))
        if i < len(segments) - 1:
            out.append(pause)

    merged = np.concatenate(out)
    return normalize_audio(merged)


def write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    sf.write(path, audio, sample_rate)


def write_audio(path: str | Path, audio: np.ndarray, sample_rate: int, output_format: str = "wav") -> None:
    fmt = output_format.strip().lower()
    target = str(path)

    if fmt == "wav":
        sf.write(target, audio, sample_rate)
        return

    if fmt == "mp3":
        try:
            from pydub import AudioSegment
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("MP3 export needs `pydub` (and ffmpeg installed on system).") from exc

        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        segment = AudioSegment(
            data=pcm16.tobytes(),
            sample_width=2,
            frame_rate=sample_rate,
            channels=1,
        )
        segment.export(target, format="mp3", bitrate="192k")
        return

    raise ValueError(f"Unsupported output format: {output_format}")
