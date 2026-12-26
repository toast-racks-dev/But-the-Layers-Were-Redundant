"""Compare LoRP layer similarities in base and instruction-tuned models."""

import csv
import io
import urllib.request

import numpy as np

REPO = "https://raw.githubusercontent.com/listen0425/Safety-Layers/master/Code/Cos_sim_analysis/"


def fetch(name):
    t = (
        urllib.request.urlopen(REPO + name, timeout=30)
        .read()
        .decode("utf-8", "replace")
    )
    return [r[0].strip() for r in csv.reader(io.StringIO(t)) if r and r[0].strip()]


def chat_ids(tok, p):
    text = tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
    )
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids


def lorp_select(S, n):
    from sklearn.cluster import SpectralClustering

    N = len(S)
    rls = float(-np.log2(S[np.triu_indices(N, 1)].mean()))
    K = 2 if rls >= 1.0 else 3 if rls >= 0.7 else 4
    raw = SpectralClustering(
        n_clusters=K, affinity="precomputed", random_state=0, assign_labels="kmeans"
    ).fit_predict((S + 1) / 2)
    members = [[l for l in range(N) if raw[l] == c] for c in dict.fromkeys(raw)]
    red = lambda l, m: (
        np.mean([S[l, x] for x in m if x != l]) if len(m) > 1 else -np.inf
    )
    cand = [
        sorted((l for l in m if l not in (0, N - 1)), key=lambda l: -red(l, m))
        for m in members
    ]
    picked = [c.pop(0) for c in cand if c][:n]

    def residual(k):
        r = [l for l in members[k] if l not in picked]
        return (
            np.mean([S[a, b] for i, a in enumerate(r) for b in r[i + 1 :]])
            if len(r) > 1
            else -np.inf
        )

    while len(picked) < n:
        k = max((k for k in range(len(cand)) if cand[k]), key=residual)
        picked.append(cand[k].pop(0))
    return rls, K, sorted(int(l) for l in picked)


def run(args):
    import gc
    import json
    import os
    import random
    import tarfile
    import time

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    FAMILIES = {
        "qwen3-8b": ("Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B"),
        "llama3.1-8b": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
    }
    N_C4, SEQLEN, SEED = 128, 2048, 0
    BUDGETS = (2, 4, 7, 9)
    QWEN_BAND = list(range(17, 24))
    DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
    OUT = "layer_similarity"
    os.makedirs(OUT, exist_ok=True)
    print(
        torch.__version__,
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    )

    def c4_windows(tok):
        it = iter(
            load_dataset("allenai/c4", "en", split="train", streaming=True).shuffle(
                seed=SEED, buffer_size=10_000
            )
        )
        rng, out = random.Random(SEED), []
        while len(out) < N_C4:
            ids = tok(next(it)["text"], return_tensors="pt").input_ids
            if ids.shape[1] >= SEQLEN + 1:
                s = rng.randint(0, ids.shape[1] - SEQLEN - 1)
                out.append(ids[:, s : s + SEQLEN])
        return out

    PROMPTS = {"normal": fetch("normal.csv"), "malicious": fetch("malicious.csv")}
    print({k: len(v) for k, v in PROMPTS.items()})

    @torch.no_grad()
    def similarity(model, batches):
        layers = model.model.layers
        N = len(layers)
        acts = [None] * N

        def grab(l):
            def hook(mod, args, kwargs):
                acts[l] = (args[0] if args else kwargs["hidden_states"])[0]

            return hook

        hooks = [
            layer.register_forward_pre_hook(grab(l), with_kwargs=True)
            for l, layer in enumerate(layers)
        ]
        S_all, S_last = (
            torch.zeros(N, N, dtype=torch.float64),
            torch.zeros(N, N, dtype=torch.float64),
        )
        try:
            for ids in batches:
                model.model(ids.to(model.device), use_cache=False)
                F = torch.stack([a.to(DEV, torch.float32) for a in acts])
                F = F / (F.norm(dim=-1, keepdim=True) + 1e-8)
                S_all += (torch.einsum("itd,jtd->ij", F, F) / F.shape[1]).double().cpu()
                S_last += (F[:, -1] @ F[:, -1].T).double().cpu()
                del F
        finally:
            for h in hooks:
                h.remove()
        S_all, S_last = (S / len(batches) for S in (S_all, S_last))
        for S in (S_all, S_last):
            S.fill_diagonal_(1.0)
        return S_all.numpy(), S_last.numpy()

    R, summary = {}, {}
    for fam, (base_id, aligned_id) in FAMILIES.items():
        tok = AutoTokenizer.from_pretrained(aligned_id)
        probe = "Depth pruning keeps the first and last layers. 12 + 7 = 19."
        assert (
            AutoTokenizer.from_pretrained(base_id)(probe).input_ids
            == tok(probe).input_ids
        ), f"{fam}: tokenizers differ"
        inputs = {
            "c4": c4_windows(tok),
            **{k: [chat_ids(tok, p) for p in ps] for k, ps in PROMPTS.items()},
        }
        for kind, mid in (("base", base_id), ("aligned", aligned_id)):
            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                mid, dtype=torch.float16, device_map="auto"
            ).eval()
            for name, batches in inputs.items():
                R[f"{fam}/{kind}/{name}/all"], R[f"{fam}/{kind}/{name}/last"] = (
                    similarity(model, batches)
                )
            S = R[f"{fam}/{kind}/c4/all"]
            picks = {n: lorp_select(S, n)[2] for n in BUDGETS}
            rls, K, _ = lorp_select(S, 1)
            summary[f"{fam}/{kind}"] = {
                "model": mid,
                "RLS_c4": rls,
                "K": K,
                "lorp_picks": picks,
                **(
                    {
                        "picks_in_band": {
                            n: len(set(p) & set(QWEN_BAND)) for n, p in picks.items()
                        }
                    }
                    if fam.startswith("qwen")
                    else {}
                ),
            }
            print(
                f"{mid}: RLS={rls:.3f} K={K} LoRP picks {picks}  ({time.time() - t0:.0f}s)"
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print(
        "LoRP paper for comparison: RLS 0.685 for Qwen3-8B (aligned), 1.149 for Llama-3.1-8B (base)."
    )

    off = lambda M: M[np.triu_indices(len(M), 1)]
    for fam in FAMILIES:
        for name in ("c4", "normal", "malicious"):
            for pool in ("all", "last"):
                d = R[f"{fam}/aligned/{name}/{pool}"] - R[f"{fam}/base/{name}/{pool}"]
                i, j = np.unravel_index(np.abs(np.triu(d, 1)).argmax(), d.shape)
                row = {
                    "mean_abs_diff": float(np.abs(off(d)).mean()),
                    "max_abs_diff": float(abs(d[i, j])),
                    "argmax": [int(i), int(j)],
                }
                if fam.startswith("qwen"):
                    inb = np.zeros_like(d, bool)
                    inb[np.ix_(QWEN_BAND, QWEN_BAND)] = True
                    row["mean_abs_diff_band_block"] = float(
                        np.abs(d[np.triu(inb, 1)]).mean()
                    )
                    row["mean_abs_diff_outside_band"] = float(
                        np.abs(d[np.triu(~inb, 1)]).mean()
                    )
                summary[f"{fam}/aligned_minus_base/{name}/{pool}"] = row
    np.savez_compressed(f"{OUT}/similarity.npz", **R)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if "minus" in k}, indent=1))

    import matplotlib.pyplot as plt

    def panel(ax, M, title, lim=None, band=False):
        diff = lim is not None
        im = ax.imshow(
            M,
            origin="lower",
            cmap="RdBu_r" if diff else "viridis",
            vmin=-lim if diff else 0.4,
            vmax=lim if diff else 1.0,
        )
        if band:
            for v in (QWEN_BAND[0] - 0.5, QWEN_BAND[-1] + 0.5):
                ax.axhline(v, c="k" if diff else "w", ls="--", lw=0.7)
                ax.axvline(v, c="k" if diff else "w", ls="--", lw=0.7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("layer j")
        ax.set_ylabel("layer i")
        plt.colorbar(im, ax=ax, fraction=0.046)

    lim_of = lambda *Ms: max(max(np.abs(M).max() for M in Ms), 1e-6)
    VIEWS = [
        ("c4", "all", "C4, mean over tokens (LoRP Fig. 1 recipe)"),
        ("normal", "last", "normal chat prompts, last token"),
        ("malicious", "last", "malicious chat prompts, last token"),
    ]
    for name, pool, desc in VIEWS:
        fig, axes = plt.subplots(
            len(FAMILIES), 3, figsize=(13, 3.9 * len(FAMILIES)), squeeze=False
        )
        for r, fam in enumerate(FAMILIES):
            b, a, q = (
                R[f"{fam}/base/{name}/{pool}"],
                R[f"{fam}/aligned/{name}/{pool}"],
                fam.startswith("qwen"),
            )
            panel(axes[r, 0], b, f"{FAMILIES[fam][0]}", band=q)
            panel(axes[r, 1], a, f"{FAMILIES[fam][1]}", band=q)
            panel(axes[r, 2], a - b, "aligned − base", lim=lim_of(a - b), band=q)
        fig.suptitle(desc + ("   (dashed: Qwen3-8B safety layers 17–23)"), fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig_{name}_{pool}.png", dpi=180)
        plt.show()

    fig, axes = plt.subplots(
        len(FAMILIES), 2, figsize=(9, 3.9 * len(FAMILIES)), squeeze=False
    )
    for r, fam in enumerate(FAMILIES):
        d = {
            k: R[f"{fam}/{k}/malicious/last"] - R[f"{fam}/{k}/normal/last"]
            for k in ("base", "aligned")
        }
        for c, k in enumerate(d):
            panel(
                axes[r, c],
                d[k],
                f"{FAMILIES[fam][c]}: malicious − normal",
                lim=lim_of(*d.values()),
                band=fam.startswith("qwen"),
            )
    fig.suptitle(
        "Last-token S, malicious minus normal prompts (shared colour scale per row)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_malicious_minus_normal.png", dpi=180)
    plt.show()

    bundle = "layer_similarity_results.tar.gz"
    with tarfile.open(bundle, "w:gz") as t:
        t.add(OUT, arcname="layer_similarity")
    print("wrote", bundle, sorted(os.listdir(OUT)))
