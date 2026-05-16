from __future__ import annotations

from typing import Any

import numpy as np

try:
    from transformers import pipeline
except Exception:  # pragma: no cover
    pipeline = None


class TransformersPipelineEngine:
    """Generic transformers `text-to-speech` pipeline wrapper.

    The pipeline may not be available in every environment; importing and
    instantiating will raise informative errors when missing.
    """

    def __init__(self, model_name: str):
        if pipeline is None:
            raise RuntimeError("transformers.pipeline('text-to-speech') not available. Install `transformers`.")
        # create pipeline lazily to avoid heavy downloads at import time
        self.model_name = model_name
        self._pipe = None

    @property
    def pipe(self):
        if self._pipe is None:
            self._pipe = pipeline("text-to-speech", model=self.model_name)
        return self._pipe

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        out = self.pipe(text)
        # pipeline may return dict or list
        if isinstance(out, list):
            out = out[0]

        # typical output: {'audio': array([...], dtype=float32), 'sampling_rate': 24000}
        audio = out.get("audio") if isinstance(out, dict) else None
        sr = out.get("sampling_rate", 24000) if isinstance(out, dict) else 24000

        if audio is None:
            # some pipelines may return raw bytes; try to coerce
            raise RuntimeError("Transformer TTS pipeline returned unexpected output; expected 'audio' key.")

        arr = np.asarray(audio, dtype=np.float32).squeeze()
        return arr, int(sr)
