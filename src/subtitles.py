"""Subtitles for narrated audio.

The engine reports how long each chunk of text took to say, so chunk edges are exact.
Inside a chunk, sentence edges are first placed by their share of the characters, then
moved to the nearest pause in the audio, where a narrator breathes between sentences."""
from __future__ import annotations

import re

import numpy as np

from .chaptering import _sentence_ends

MODES = ("off", "sentence", "phrase")
SUBTITLE_FORMATS = ("srt", "vtt")
MAX_CHARS = 84  # About two lines of 42 characters, the usual subtitle width.
UNMATCHED = 0.35  # Cost of leaving an edge where the characters put it, in segment lengths.

_PHRASE = re.compile(r'(?<=[,;:–—])\s+')


def silences(audio, rate: int, floor: float = 0.02, shortest: float = 0.12) -> list[tuple[float, float]]:
    """Quiet stretches of at least `shortest` seconds, as (start, end) in seconds."""
    samples = np.abs(np.asarray(audio, dtype=np.float32).reshape(-1))
    step = max(1, int(rate * 0.01))
    frames = len(samples) // step
    if not frames:
        return []
    loud = samples[:frames * step].reshape(frames, step).max(axis=1)
    quiet = loud < floor * max(float(loud.max()), 1e-6)
    spans, start = [], None
    for i, still in enumerate(np.append(quiet, False)):
        if still and start is None:
            start = i
        elif not still and start is not None:
            if (i - start) * step / rate >= shortest:
                spans.append((start * step / rate, i * step / rate))
            start = None
    return spans


def pieces(text: str, mode: str) -> list[str]:
    """Caption texts: sentences, or phrases split at commas too; long ones cut at word edges."""
    text = " ".join(text.split())
    # The narration's own sentence rule: closing quotes stay, "Dr." and "1848." do not end a sentence.
    cuts = [0, *_sentence_ends(text, 0, len(text)), len(text)]
    parts = [text[a:b].strip() for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]
    if mode == "phrase":
        parts = [q for p in parts for q in _PHRASE.split(p) if q.strip()]
    out = []
    for part in parts:
        while len(part) > MAX_CHARS:
            cut = part.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > MAX_CHARS // 3 else MAX_CHARS
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            out.append(part)
    return out


def captions(segments: list[dict], mode: str, offset: float = 0.0) -> list[tuple[float, float, str]]:
    """segments: dicts with text, start, end (seconds in the chapter) and silences inside it."""
    result = []
    for segment in segments:
        texts = pieces(segment["text"], mode)
        if not texts:
            continue
        start, end = segment["start"], segment["end"]
        weights = np.cumsum([len(t) + 1 for t in texts], dtype=float)
        edges = [start + (end - start) * w / weights[-1] for w in weights[:-1]]
        bounds = [start] + match_pauses(edges, segment.get("silences", []), start, end) + [end]
        result += [(offset + a, offset + b, t) for a, b, t in zip(bounds, bounds[1:], texts)]
    return result


def match_pauses(edges: list[float], quiet: list[tuple[float, float]], start: float, end: float) -> list[float]:
    """Move estimated edges onto pauses, keeping their order. A pause costs its distance from the
    edge, in segment lengths, less a bonus for being long: sentence ends get the longest pauses.
    An edge stays put when no pause is worth more than UNMATCHED."""
    # Silence at either end of a chunk lies outside its sentences, never between two of them.
    pauses = [(start + (a + b) / 2, b - a) for a, b in quiet if a > 0.02 and b < end - start - 0.02]
    if not edges or not pauses:
        return edges
    length = max(end - start, 1e-6)

    def cost(edge, pause):
        # Up to 0.5 off for a full sentence pause (0.6 s); a short breath earns little, so it
        # cannot pull an edge from far away just because it is the only pause there is.
        return abs(pause[0] - edge) / length - 0.5 * min(pause[1] / 0.6, 1.0)

    k, m = len(edges), len(pauses)
    # best[i][j]: lowest cost for the first i edges using only the first j pauses.
    best = np.zeros((k + 1, m + 1))
    best[1:, 0] = np.cumsum([UNMATCHED] * k)
    choice = {}
    for i in range(1, k + 1):
        for j in range(1, m + 1):
            options = [(best[i][j - 1], "skip pause"), (best[i - 1][j] + UNMATCHED, "keep edge"),
                       (best[i - 1][j - 1] + cost(edges[i - 1], pauses[j - 1]), "match")]
            best[i][j], choice[i, j] = min(options, key=lambda o: o[0])
    out, i, j = list(edges), k, m
    while i and j:
        step = choice[i, j]
        if step == "match":
            out[i - 1] = pauses[j - 1][0]
            i, j = i - 1, j - 1
        elif step == "keep edge":
            i -= 1
        else:
            j -= 1
    return out


def _stamp(seconds: float, separator: str) -> str:
    ms = max(0, round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


def _wrap(text: str) -> str:
    """Two balanced lines for anything longer than one."""
    if len(text) <= MAX_CHARS // 2:
        return text
    middle = len(text) // 2
    spaces = [i for i, c in enumerate(text) if c == " "]
    if not spaces:
        return text
    cut = min(spaces, key=lambda i: abs(i - middle))
    return text[:cut] + "\n" + text[cut + 1:]


def render(cues: list[tuple[float, float, str]], fmt: str) -> str:
    if fmt == "vtt":
        blocks = [f"{_stamp(a, '.')} --> {_stamp(b, '.')}\n{_wrap(t)}" for a, b, t in cues]
        return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"
    blocks = [f"{i}\n{_stamp(a, ',')} --> {_stamp(b, ',')}\n{_wrap(t)}" for i, (a, b, t) in enumerate(cues, 1)]
    return "\n\n".join(blocks) + "\n"
