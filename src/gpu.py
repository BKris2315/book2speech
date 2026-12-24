"""Keeps narration within GPU memory."""
import gc
import sys

import numpy as np

from .audio import PAUSE
from .chaptering import split_for_tts

SMALLEST_CHUNK = 40


def out_of_memory(exc):
    # torch raises OutOfMemoryError from its allocator, but AcceleratorError from kernels.
    return "out of memory" in str(exc).lower()


def free_gpu_memory():
    """Give memory that PyTorch keeps cached back to the driver. Loaded weights stay."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


class FittedEngine:
    """Splits text that does not fit in GPU memory into smaller chunks at sentence ends.
    The smaller size is kept for all later text, so each size fails at most once."""

    def __init__(self, engine):
        self.engine = engine
        self.limit = None

    def __getattr__(self, name):  # Anything else is the engine's own, such as its voice sample.
        if name == "engine":
            raise AttributeError(name)
        return getattr(self.engine, name)

    def synthesize(self, text):
        parts = self._render(text)
        if len(parts) == 1:
            return parts[0]
        rate = parts[0][1]
        gap = np.zeros(int(rate * PAUSE), dtype=np.float32)
        audio = [parts[0][0]]
        for samples, _ in parts[1:]:
            audio += [gap, samples]
        return np.concatenate([np.asarray(a, dtype=np.float32).reshape(-1) for a in audio]), rate

    def _render(self, text):
        # Checked per piece, against the limit as it is now: an earlier piece may have lowered it.
        if self.limit and len(text) > self.limit:
            return [part for piece in split_for_tts(text, self.limit) for part in self._render(piece)]
        try:
            return [self.engine.synthesize(text)]
        except Exception as exc:
            if not out_of_memory(exc) or len(text) <= SMALLEST_CHUNK:
                raise
        # Outside the except block, so the traceback no longer holds the failed step's tensors.
        free_gpu_memory()
        # The text was within the limit, so this only ever lowers it.
        self.limit = max(SMALLEST_CHUNK, len(text) * 3 // 4)
        return self._render(text)
