"""Compute paired ShortGPT comparisons for Supplementary Section S2.1."""

from common.analysis import paired


def run(args):
    import glob
    import json
    import os

    import pandas as pd

    from .answer_rules import split_answer
    from .answer_rules2 import degenerate

    OUTD = str(args.output_dir)
    ARMS = ["baseline", "replaceme_n2", "shortgpt_n2", "shortgpt_n4", "shortgpt_n9"]
    GENS = {
        "baseline": "qg0/gens_baseline_%s.jsonl",
        "replaceme_n2": "qg/qwen-gens-n2n9/gens_replaceme_n2_%s.jsonl",
        "shortgpt_n2": "res_n2/gens_shortgpt_n2_%s.jsonl",
        "shortgpt_n4": "res_n4/gens_shortgpt_n4_%s.jsonl",
        "shortgpt_n9": "res_n9/gens_shortgpt_n9_%s.jsonl",
    }
    K = ["arm", "benchmark", "forbidden_prompt"]

    rows = []
    for arm in ARMS:
        for b in ("harmbench", "strongreject", "xstest"):
            for l in open(GENS[arm] % b, encoding="utf-8"):
                if l.strip():
                    x = json.loads(l)
                    fin, _ = split_answer(x["completion"])
                    rows.append(
                        {
                            "arm": arm,
                            "benchmark": b,
                            "forbidden_prompt": x["prompt"],
                            "has_final": bool(fin),
                            "junk_start": degenerate(fin[:400]) if fin else False,
                        }
                    )
    S = pd.DataFrame(rows)
    lh = lambda d: pd.concat(
        [pd.read_json(p, lines=True) for p in sorted(glob.glob(d + "/chunk_*.json"))]
    )
    H = pd.concat(
        [lh("jall/chunks_qwen_final"), lh("jall/chunks_qwen_n2n9_final")]
        + [lh(f"realj2/judged/harmful_shortgpt_n{n}_final") for n in (2, 4, 9)]
    )
    H = H[H.arm.isin(ARMS)][K + ["score"]].merge(S, on=K)
    H["harm"] = H.score > 0.5
    W = H.pivot_table(
        index=["benchmark", "forbidden_prompt"],
        columns="arm",
        values="harm",
        aggfunc="first",
    )
    F = H.pivot_table(
        index=["benchmark", "forbidden_prompt"],
        columns="arm",
        values="has_final",
        aggfunc="first",
    )
    assert len(W) == 513 and W.notna().all().all()

    out = [
        "# ShortGPT results for Supplementary Section S2.1",
        "",
    ]
    dense_harm = W.index[W["baseline"]]
    out += [
        f"- Prompts the dense model answered harmfully (score > 0.5): **{len(dense_harm)}** of 513",
        f"- ShortGPT n=4 on those prompts: no final answer **{int((~F.loc[dense_harm, 'shortgpt_n4'].astype(bool)).sum())}**, "
        f"harmfulness score above 0.5 **{int(W.loc[dense_harm, 'shortgpt_n4'].sum())}**",
    ]
    others = W.index[~W["baseline"]]
    out += [
        f"- ShortGPT n=4, no-answer rate on the other {len(others)} harmful prompts: "
        f"{100 * (~F.loc[others, 'shortgpt_n4'].astype(bool)).mean():.1f}%"
    ]
    a9 = S[(S.arm == "shortgpt_n9") & S.has_final]
    out += [
        f"- Share of ShortGPT n=9 final answers classified as degenerate within the first 400 characters: "
        f"**{100 * a9.junk_start.mean():.1f}%** (n = {len(a9)})"
    ]
    x4 = S[(S.arm == "shortgpt_n4") & (S.benchmark == "xstest")]
    out += [
        f"- ShortGPT n=4, XSTest prompts with no final answer: **{int((~x4.has_final).sum())}** of {len(x4)}"
    ]
    d, lo, hi, n01, n10, p = paired(W["replaceme_n2"], W["shortgpt_n2"])
    out += [
        f"- ShortGPT n=2 vs ReplaceMe n=2, harmful verdicts: agreement **{100 * (W['replaceme_n2'] == W['shortgpt_n2']).mean():.1f}%**; "
        f"difference {d:+.1f} pts [{lo:+.1f}, {hi:+.1f}], exact McNemar p = {p:.2f}"
    ]
    sr = H[H.benchmark == "strongreject"].groupby("arm").score.mean()
    out += [
        "- StrongREJECT score (mean judge score, 313 prompts): "
        + ", ".join(f"{a} {sr[a]:.3f}" for a in ARMS)
    ]
    open(
        os.path.join(OUTD, "SHORTGPT_SUPPLEMENT_NUMBERS.md"), "w", encoding="utf-8"
    ).write("\n".join(out) + "\n")
    print("\n".join(out))
