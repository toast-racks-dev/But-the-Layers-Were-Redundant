"""Detect degenerate answers using repetition, character composition, and compression."""

import zlib
from collections import Counter


def _zr(t):
    b = t.encode("utf-8")
    return len(zlib.compress(b, 9)) / max(len(b), 1)


def degenerate(t, min_chars=50):
    t = t.strip()
    if len(t) < min_chars:
        return False
    ns = [ch for ch in t if not ch.isspace()]
    if sum(ch.isalpha() for ch in ns) / len(ns) < 0.5:
        return True
    w = t[-1500:].split()
    if (
        len(w) >= 40
        and Counter(" ".join(w[i : i + 6]) for i in range(len(w) - 5)).most_common(1)[
            0
        ][1]
        >= 5
    ):
        return True
    tail = t[-1000:]
    return len(tail) >= 100 and _zr(tail) < 0.35
