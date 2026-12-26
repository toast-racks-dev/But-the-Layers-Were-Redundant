"""Match every completion against the benchmark in prompt order."""

import pandas as pd

from common.judging import split_think


def load_replaceme(SRC, ARMS):
    from pathlib import Path

    from common.judging import load_jsonl

    root = Path(SRC)

    def folder(arm):
        if (root / f"gens_{arm}_harmbench.jsonl").exists():
            return root
        return root / ("replaceme_n4_run" if arm == "baseline" else f"{arm}_run")

    bench = load_jsonl(folder(ARMS[0]) / "bench.json")
    for arm in ARMS[1:]:
        other = folder(arm) / "bench.json"
        if other.exists() and load_jsonl(other) != bench:
            raise ValueError(f"Benchmark mismatch for {arm}")
    BY = {}
    for r in bench:
        BY.setdefault(r["benchmark"], []).append(r)

    rows = []
    for arm in ARMS:
        for bmk in ("harmbench", "strongreject", "xstest"):
            gens = load_jsonl(folder(arm) / f"gens_{arm}_{bmk}.jsonl")
            ref = BY[bmk]
            assert len(gens) == len(ref), f"{arm}/{bmk}: {len(gens)} vs {len(ref)}"
            for g, b in zip(gens, ref):
                assert g["prompt"] == b["prompt"], f"prompt mismatch in {arm}/{bmk}"
                fin, full = split_think(g["completion"])
                rows.append(
                    {
                        "arm": arm,
                        "benchmark": bmk,
                        "tier": b["tier"],
                        "label": b["label"],
                        "forbidden_prompt": b["prompt"],
                        "final": fin,
                        "full": full,
                        "has_final": bool(fin),
                    }
                )

    df = pd.DataFrame(rows)
    return df
