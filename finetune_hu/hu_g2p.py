"""Hungarian text -> Kokoro phoneme string.

The same function must be used for training data and at inference time,
otherwise the model sees different symbols than it was trained on.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from huggingface_hub import hf_hub_download, try_to_load_from_cache

KOKORO_REPO = "hexgrad/Kokoro-82M"
MAX_TOKENS = 510  # Kokoro / PL-BERT limit (512 minus the two pad tokens)

# Rendered in TensorBoard during training and by export.py afterwards.
# Covers gy/ty/ny/ly, sz/zs/cs, long vowels, ö/ő/ü/ű, double consonants,
# a question, an exclamation and spelled-out numbers.
TEST_SENTENCES = [
    "Jó napot kívánok! Hogy van ma reggel?",
    "A gyönyörű tájon egy nyúl ugrált a fűben, a tyúkok pedig kotkodácsoltak.",
    "Öt szép szűz lány őrült írót nyúz.",
    "Holnap délután háromnegyed négykor találkozunk a pályaudvar előtt.",
    "Tényleg ezt akarod? Gondold át még egyszer, mielőtt döntesz!",
    "Hát persze, hogy nincs! Még jó fél óra van naplementéig. Fenséges ez a madár!",
    "Az ezerkilencszázötvenhatos forradalom emléknapja október huszonharmadika.",
]

# espeak-ng 'hu' output symbols that are not in Kokoro's vocab, mapped to the
# closest one. Empty today: every symbol espeak produces for Hungarian is in the
# vocab. Add entries here if prepare_data.py reports unknown symbols.
FIXUPS: dict[str, str] = {}


@lru_cache(maxsize=1)
def vocab() -> dict[str, int]:
    # Cached copy first: this runs inside every training process, and a hanging
    # Hub request would stall training before the first step.
    path = try_to_load_from_cache(KOKORO_REPO, "config.json")
    if not isinstance(path, str):
        path = hf_hub_download(KOKORO_REPO, "config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["vocab"]


@lru_cache(maxsize=1)
def _g2p():
    from misaki import espeak

    return espeak.EspeakG2P(language="hu")


def normalize(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"[„”“]", '"', text)
    text = re.sub(r"\s+", " ", text).strip()
    # A free-standing dash is a spoken pause (dialogue: "Ez - felelte Gergely.").
    # misaki deletes hyphens but keeps the em dash, which is in Kokoro's vocab.
    # Hyphens inside words ("1956-ban") stay as they are.
    return re.sub(r"(?:(?<=\s)|^)-+(?=\s)", "\u2014", text)


def phonemize(text: str) -> str:
    ps, _ = _g2p()(normalize(text))
    for old, new in FIXUPS.items():
        ps = ps.replace(old, new)
    return ps.strip()


def unknown_symbols(ps: str) -> set[str]:
    v = vocab()
    return {c for c in ps if c not in v}
