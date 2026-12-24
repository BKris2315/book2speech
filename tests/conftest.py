"""Keeps every test away from the user's real settings, app data (voices, queue), model cache and output folder."""
import os
from pathlib import Path

import pytest

from src.voices import app_data, library

try:
    from PyQt6.QtCore import QSettings
except ImportError:  # pragma: no cover - the desktop tests need PyQt6 anyway
    QSettings = None

try:
    from huggingface_hub import constants as hf_constants
except ImportError:  # pragma: no cover
    hf_constants = None

OFFLINE_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def real_settings_file():
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "Book2Speech" / "Studio.conf"


def snapshot(path):
    """Contents of a file, or of every file below a folder, or None when it does not exist."""
    if path.is_file():
        return path.read_bytes()
    if path.is_dir():
        return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}
    return None


def listing(path):
    """Names, sizes and times of everything below a folder: model files are too big to read."""
    if not path.is_dir():
        return None
    return sorted((str(p), p.lstat().st_size, p.lstat().st_mtime_ns) for p in path.rglob("*"))


@pytest.fixture(autouse=True, scope="session")
def guard_model_cache():
    """Fails the run if any test changed the real Hugging Face cache."""
    if hf_constants is None:  # pragma: no cover
        yield
        return
    cache = Path(hf_constants.HF_HUB_CACHE)
    before = listing(cache)
    yield
    assert listing(cache) == before, f"A test changed the real model cache {cache}"


@pytest.fixture(autouse=True, scope="session")
def guard_user_files():
    """Fails the run if any test changed the real settings file, app data folder or voice library."""
    watched = [real_settings_file(), app_data(), library()]  # Read before any test points them elsewhere.
    before = [snapshot(path) for path in watched]
    yield
    for path, old in zip(watched, before):
        assert snapshot(path) == old, f"A test changed the user's real {path}"


@pytest.fixture(autouse=True)
def isolated_user_files(tmp_path, monkeypatch):
    """Fresh, empty settings, app data, voice library and output folder for each test."""
    monkeypatch.setenv("BOOK2SPEECH_DATA", str(tmp_path / "data" / "book2speech"))
    monkeypatch.setenv("BOOK2SPEECH_VOICES", str(tmp_path / "voices"))
    monkeypatch.setenv("BOOK2SPEECH_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))  # For narrator processes started by the test.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    if hf_constants is not None:  # Read once at import in this process, so set the constant itself.
        monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    for name in OFFLINE_VARIABLES:  # Each test starts online, and whatever it sets is undone after it.
        monkeypatch.setenv(name, "0")
        monkeypatch.delenv(name)
    if QSettings is not None:
        # Qt reads XDG_CONFIG_HOME only once per process, so set the path itself.
        for fmt in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
            QSettings.setPath(fmt, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    yield tmp_path
