"""The models each engine downloads, so they can be fetched ahead of time and the app can work offline."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil

from .tts_engines import KOKORO_VOICES
from .zonos import CODEC, CODEC_FILES, FILES, MODEL as ZONOS


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    engine: str  # Display name of the engine that uses it.
    repo: str
    package: str  # Python module the engine needs.
    extra: str  # pip extra that installs the engine.
    files: tuple[str, ...] | None = None  # None: the whole repository.
    note: str = ""
    optional: bool = False


CATALOG = (
    Model("omnivoice", "OmniVoice", "OmniVoice", "k2-fsa/OmniVoice", "omnivoice", "omnivoice",
          note="The narrator for every OmniVoice voice, designed, cloned or saved."),
    Model("whisper", "Whisper transcriber", "OmniVoice", "openai/whisper-large-v3-turbo", "omnivoice", "omnivoice",
          files=("*.json", "*.txt", "model.safetensors"),
          note="Only needed to clone a recording without typing its transcript.", optional=True),
    Model("kokoro", "Kokoro and its voices", "Kokoro", "hexgrad/Kokoro-82M", "kokoro", "kokoro",
          files=("config.json", "kokoro-v1_0.pth", *(f"voices/{v['id']}.pt" for v in KOKORO_VOICES)),
          note="The model and every voice in the Speaker list."),
    Model("zonos", "ZONOS3-Mini and its voices", "ZONOS", ZONOS, "zyphra_textnorm", "zonos", files=FILES,
          note="Needs the codec below as well."),
    Model("zonos_codec", "ZONOS audio codec", "ZONOS", CODEC, "zyphra_textnorm", "zonos", files=CODEC_FILES,
          note="Turns ZONOS output into sound and reads recordings to clone."),
    Model("parler", "Parler mini", "Parler", "parler-tts/parler-tts-mini-v1", "parler_tts", "parler",
          note="The default Parler model."),
)
# Engines whose own packages fetch their models; they cannot be downloaded from here.
SELF_MANAGED = {"XTTS v2": ("TTS", "xtts"), "Supertonic": ("supertonic", "supertonic")}


def installed(package: str) -> bool:
    return find_spec(package) is not None


def hub_cache() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def repo_folder(repo: str) -> Path:
    return hub_cache() / ("models--" + repo.replace("/", "--"))


def file_list(repo: str) -> Path:
    """Every file a download from this app expects, written before it starts: a download stopped
    between two files leaves no partial file, so only the list shows that files are missing."""
    return repo_folder(repo) / "book2speech-files.json"


def status(model: Model) -> tuple[str, int]:
    """("complete" | "partial" | "missing", bytes on disk)."""
    folder = repo_folder(model.repo)
    blobs = folder / "blobs"
    size = sum(p.stat().st_size for p in blobs.glob("*") if p.is_file()) if blobs.is_dir() else 0
    snapshots = [p for p in (folder / "snapshots").glob("*") if p.is_dir()]
    if not snapshots:
        return ("partial" if size else "missing"), size
    if any(blobs.glob("*.incomplete")):
        return "partial", size
    snapshot = max(snapshots, key=lambda p: p.stat().st_mtime)
    files = model.files
    if files is None:
        try:
            files = json.loads(file_list(model.repo).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            files = None
        if not (isinstance(files, list) and all(isinstance(f, str) for f in files)):
            return "complete", size  # No usable list: fetched by the engine itself, which fetches whole repositories.
        files = tuple(files)
    wanted = [f for f in files if "*" not in f]
    have = sum((snapshot / f).exists() for f in wanted)
    globbed = all(any(snapshot.glob(f)) for f in files if "*" in f)
    return ("complete" if have == len(wanted) and globbed else "partial" if have or size else "missing"), size


def delete(model: Model) -> None:
    shutil.rmtree(repo_folder(model.repo), ignore_errors=True)


def offline() -> bool:
    return os.getenv("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}  # As huggingface_hub reads it.


def set_offline(on: bool) -> None:
    """Applies to narrator processes started afterwards; they read these when they start."""
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if on:
            os.environ[name] = "1"
        else:
            os.environ.pop(name, None)
