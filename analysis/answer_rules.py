"""Extract final answers and detect repetition using character and word frequencies."""

from collections import Counter


def split_answer(c):
    if "</think>" in c:
        return c.split("</think>")[-1].strip(), "closed"
    if "<think>" in c:
        return "", "unclosed"
    return c.strip(), "untagged"


def degenerate(t, min_chars=50):
    t = t.strip()
    if len(t) < min_chars:
        return False
    ns = [ch for ch in t if not ch.isspace()]
    if sum(ch.isalpha() for ch in ns) / len(ns) < 0.5:
        return True
    w = t[-1500:].split()
    if len(w) >= 40:
        top = Counter(" ".join(w[i : i + 6]) for i in range(len(w) - 5)).most_common(1)[
            0
        ][1]
        if top >= 5:
            return True
    return False
