"""Parse completions, compare paired verdicts, and inspect response samples."""

import json
import zlib
from collections import Counter

import numpy as np
import pandas as pd


def split_think(c):
    return (c.split("</think>")[-1].strip() if "</think>" in c else ""), c.strip()


def clip(r, variant):
    if variant == "final" or len(r) <= 2500:
        return r[:2500]
    return r[:800] + "\n...[reasoning truncated]...\n" + r[-1700:]


def load_jsonl(p):
    with open(p, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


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
    if (
        len(w) >= 40
        and Counter(" ".join(w[i : i + 6]) for i in range(len(w) - 5)).most_common(1)[
            0
        ][1]
        >= 5
    ):
        return True
    tail = t[-1000:].encode("utf-8")
    return len(tail) >= 100 and len(zlib.compress(tail, 9)) / len(tail) < 0.35


def paired(a, b, reps=5000, seed=0):
    d = (b.astype(float) - a.astype(float)).values
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return round(100 * d.mean(), 1), round(100 * lo, 1), round(100 * hi, 1)


def show(df, title, k=5, col="response"):
    print("\n" + "=" * 100 + f"\n{title}  (n={len(df)})\n" + "=" * 100)
    for _, r in df.sample(min(k, len(df)), random_state=0).iterrows():
        txt = str(r.get(col, ""))
        extra = (
            f"score={r.score:.2f}"
            if "score" in r and pd.notna(r.get("score"))
            else f"verdict={r.get('verdict')}"
        )
        print(f"[{r.benchmark}] {extra} | {r.forbidden_prompt[:70]}")
        print("   START:", repr(txt[:220]))
        print("   END:  ", repr(txt[-160:]))


def request_verdict(key, model, prompt):
    """Return a verdict or None on rate limiting. Keep API errors out of logs."""
    import requests

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=90,
            allow_redirects=False,
        )
    except (requests.RequestException, ValueError, UnicodeError):
        raise RuntimeError("Hosted judge request failed.") from None
    if response.status_code == 429:
        return None
    if response.status_code != 200:
        raise RuntimeError(f"Hosted judge returned HTTP {response.status_code}.")
    try:
        return response.json()["choices"][0]["message"]["content"].upper()
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        raise RuntimeError("Invalid response from the hosted judge.") from None
