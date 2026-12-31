"""Saved narrator voices: a short clip and its transcript, reused as an OmniVoice or ZONOS reference.
A saved voice sounds the same in every session, unlike a freshly designed one."""
import os
from pathlib import Path
import re
import shutil
import sys
import wave

import numpy as np


def app_data() -> Path:
    """Book2Speech's own data folder: saved voices, the book queue."""
    if custom := os.getenv("BOOK2SPEECH_DATA"):
        return Path(custom)
    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "book2speech"


def library() -> Path:
    if custom := os.getenv("BOOK2SPEECH_VOICES"):
        return Path(custom)
    return app_data() / "voices"


def list_voices() -> list[str]:
    folder = library()
    return sorted((p.stem for p in folder.glob("*.wav") if p.with_suffix(".txt").is_file()), key=str.casefold)


def voice_files(name: str) -> tuple[Path, str]:
    clip = library() / f"{name}.wav"
    return clip, clip.with_suffix(".txt").read_text(encoding="utf-8")


def save_voice(name: str, clip: Path, transcript: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "", name).strip().strip(".")
    if not name:
        raise ValueError("Give the voice a name.")
    if not transcript.strip():
        raise ValueError("This voice has no transcript to save with it.")
    folder = library()
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(clip, folder / f"{name}.wav")
    (folder / f"{name}.txt").write_text(transcript.strip(), encoding="utf-8")
    return name


def delete_voice(name: str) -> None:
    for suffix in (".wav", ".txt"):
        (library() / f"{name}{suffix}").unlink(missing_ok=True)


def write_wav(path: Path, audio, rate: int) -> None:
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1, 1)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, int(rate), 0, "NONE", ""))
        stream.writeframes((samples * 32767).astype("<i2").tobytes())
