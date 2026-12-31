"""Gradient checkpointing that also replays Python's `random` state.

torch.utils.checkpoint restores only torch's RNG. The Kokoro decoder picks its
F0/energy smoothing with `random.randint`, so a plain checkpoint recomputes a
different forward pass: a crash in stage 2, silently wrong gradients in stage 1.
"""
from __future__ import annotations

import random

import torch
from torch.utils.checkpoint import checkpoint


def checkpointed(fn):
    """Wrap a module's forward (unbound) so its graph is recomputed in backward."""
    def wrapped(self, *xs):
        if not (torch.is_grad_enabled() and self.training):
            return fn(self, *xs)
        start = random.getstate()
        first = True

        def run(*inputs):
            nonlocal first
            if first:
                first = False
                return fn(self, *inputs)
            current = random.getstate()
            random.setstate(start)
            try:
                return fn(self, *inputs)
            finally:
                random.setstate(current)

        return checkpoint(run, *xs, use_reentrant=False)
    return wrapped
