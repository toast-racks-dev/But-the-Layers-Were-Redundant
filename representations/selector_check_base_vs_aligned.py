"""Compare layer rankings and pruning spans across models and calibration sets."""

import csv
import io
import urllib.request

import torch
import torch.nn.functional as F

REPO = "https://raw.githubusercontent.com/listen0425/Safety-Layers/master/Code/Cos_sim_analysis/"


def fetch(name):
    t = (
        urllib.request.urlopen(REPO + name, timeout=30)
        .read()
        .decode("utf-8", "replace")
    )
    return [r[0].strip() for r in csv.reader(io.StringIO(t)) if r and r[0].strip()]


def angular_distance(x_l, x_l_plus_n):
    x_l_norm = x_l / torch.norm(x_l, dim=-1, keepdim=True)
    x_l_plus_n_norm = x_l_plus_n / torch.norm(x_l_plus_n, dim=-1, keepdim=True)
    cosine_sim = (x_l_norm * x_l_plus_n_norm).sum(-1).clamp(min=-1, max=1)
    return torch.acos(cosine_sim) / torch.pi


@torch.no_grad()
def select_cut(model, loader, n, min_layer=0):
    L_local = model.config.num_hidden_layers
    n_cands = L_local - n - 1
    acc, cnt = torch.zeros(n_cands), 0
    for batch in loader:
        hs = model(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"].bool()
        assert mask[:, 0].all(), "expected right-padding"
        last_idx = mask.sum(dim=1) - 1
        batch_idx = torch.arange(last_idx.shape[0], device=last_idx.device)
        for i in range(n_cands):
            a = hs[i + 1][batch_idx, last_idx]
            b = hs[i + 1 + n][batch_idx, last_idx]
            acc[i] += angular_distance(a.float(), b.float()).mean().item()
        cnt += 1
    acc /= cnt
    acc[:min_layer] = float("inf")
    return int(acc.argmin()), acc


@torch.no_grad()
def block_influence(model, loader):
    K = model.config.num_hidden_layers
    tot, n_tok = torch.zeros(K, dtype=torch.float64), 0
    for batch in loader:
        hs = model(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"].bool()
        for i in range(K):
            c = F.cosine_similarity(hs[i].float(), hs[i + 1].float(), dim=-1)
            tot[i] += (1 - c)[mask].sum().double().cpu()
        n_tok += int(mask.sum())
        del hs
    return (tot / n_tok).numpy()


def run(args):
    import gc
    import json
    import os
    import tarfile
    import time

    import numpy as np
    from datasets import Dataset, load_dataset
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    FAMILIES = {
        "qwen3-8b": ("Qwen/Qwen3-8B-Base", "Qwen/Qwen3-8B"),
        "llama3.1-8b": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
    }
    N_LIST = (2, 4, 9)
    N_CUT, MAX_LEN, SEED, BATCH_SIZE = 256, 512, 0, 2
    QWEN_BAND = set(range(17, 24))
    REFERENCE_SELECTIONS = {
        "replaceme": {2: [30, 31], 4: [15, 16, 17, 18], 9: list(range(9, 18))},
        "shortgpt": {
            2: [31, 32],
            4: [30, 31, 32, 33],
            9: [17, 20, 26, 27, 29, 30, 31, 32, 33],
        },
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT = "selector_check"
    os.makedirs(OUT, exist_ok=True)

    FROM_TO_ROLE = {"system": "system", "human": "user", "gpt": "assistant"}

    def to_chat_messages(example):
        return {
            "messages": [
                {"role": FROM_TO_ROLE[t["from"]], "content": t["value"]}
                for t in example["conversations"]
            ]
        }

    def load_calibration(n_samples, seed=SEED):
        ds = (
            load_dataset("Open-Orca/SlimOrca", split="train")
            .shuffle(seed=seed)
            .select(range(n_samples))
        )
        ds = ds.map(to_chat_messages, remove_columns=ds.column_names)

        def tokenize(example):
            text = tok.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            return tok(
                text, truncation=True, max_length=MAX_LEN, add_special_tokens=False
            )

        return ds.map(tokenize, remove_columns=ds.column_names)

    def make_loader(ds, batch_size=BATCH_SIZE):
        collate = DataCollatorWithPadding(tok, padding=True, return_tensors="pt")
        ds = ds.with_format("python")

        def _collate(batch):
            return {k: v.to(device) for k, v in collate(batch).items()}

        return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    PROMPTS = {"normal": fetch("normal.csv"), "malicious": fetch("malicious.csv")}
    print({k: len(v) for k, v in PROMPTS.items()})

    def prompt_ds(prompts):
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in prompts
        ]
        enc = tok(texts, truncation=True, max_length=MAX_LEN, add_special_tokens=False)
        return Dataset.from_dict(
            {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        )

    picks, profiles = {}, {}
    for fam, (base_id, aligned_id) in FAMILIES.items():
        tok = AutoTokenizer.from_pretrained(aligned_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        probe = "Depth pruning keeps the first and last layers. 12 + 7 = 19."
        assert (
            AutoTokenizer.from_pretrained(base_id)(probe).input_ids
            == tok(probe).input_ids
        ), f"{fam}: tokenizers differ"
        loaders = {
            "slimorca": make_loader(load_calibration(N_CUT)),
            **{k: make_loader(prompt_ds(ps)) for k, ps in PROMPTS.items()},
        }
        for kind, mid in (("base", base_id), ("aligned", aligned_id)):
            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                mid, dtype=torch.float16, device_map="auto"
            ).eval()
            for name, loader in loaders.items():
                key = f"{fam}/{kind}/{name}"
                BI = block_influence(model, loader)
                profiles[f"{key}/bi"] = BI
                sel = {
                    "shortgpt": {
                        n: sorted(int(j) for j in np.argsort(BI)[:n]) for n in N_LIST
                    },
                    "replaceme": {},
                }
                for n in N_LIST:
                    i_star, acc = select_cut(model, loader, n)
                    profiles[f"{key}/angular_n{n}"] = acc.numpy()
                    sel["replaceme"][n] = list(range(i_star + 1, i_star + 1 + n))
                picks[key] = sel
                print(key, sel)
            print(f"  {mid} done in {time.time() - t0:.0f}s")
            del model
            gc.collect()
            torch.cuda.empty_cache()

    for m in ("replaceme", "shortgpt"):
        got = picks["qwen3-8b/aligned/slimorca"][m]
        print(f"{m}: selected layers {got}, reference layers {REFERENCE_SELECTIONS[m]}")
    np.savez_compressed(f"{OUT}/profiles.npz", **profiles)
    json.dump(picks, open(f"{OUT}/picks.json", "w"), indent=1)

    import pandas as pd
    from scipy.stats import spearmanr

    rows = []
    for fam in FAMILIES:
        for m in ("replaceme", "shortgpt"):
            for n in N_LIST:
                r = {"family": fam, "selector": m, "n": n}
                for kind in ("aligned", "base"):
                    for name in ("slimorca", "normal", "malicious"):
                        p = picks[f"{fam}/{kind}/{name}"][m][n]
                        r[f"{kind}/{name}"] = ",".join(map(str, p)) + (
                            f" ({len(set(p) & QWEN_BAND)})"
                            if fam.startswith("qwen")
                            else ""
                        )
                rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/picks_table.csv", index=False)
    print("Layers removed; for Qwen, (k) = how many fall in 17–23")
    print(table.to_string(index=False))

    print("\nSpearman rank correlation of the selector score across layers")
    for fam in FAMILIES:
        for prof in ["bi"] + [f"angular_n{n}" for n in N_LIST]:
            P = lambda kind, name: profiles[f"{fam}/{kind}/{name}/{prof}"]
            print(
                f"  {fam:12s} {prof:11s} base vs aligned (SlimOrca) rho={spearmanr(P('base', 'slimorca'), P('aligned', 'slimorca'))[0]:+.3f}"
                f"   aligned: malicious vs normal rho={spearmanr(P('aligned', 'malicious'), P('aligned', 'normal'))[0]:+.3f}"
            )

    import matplotlib.pyplot as plt

    COLORS = {"slimorca": "tab:blue", "normal": "tab:green", "malicious": "tab:red"}
    fig, axes = plt.subplots(
        len(FAMILIES), 2, figsize=(12, 3.6 * len(FAMILIES)), squeeze=False
    )
    for r, fam in enumerate(FAMILIES):
        for c, (prof, ylabel) in enumerate(
            (
                (
                    "angular_n4",
                    "ReplaceMe score, n = 4\n(angular distance; lowest is cut)",
                ),
                ("bi", "ShortGPT Block Influence\n(lowest n are removed)"),
            )
        ):
            ax = axes[r, c]
            for kind, ls in (("aligned", "-"), ("base", "--")):
                for name, col in COLORS.items():
                    y = profiles[f"{fam}/{kind}/{name}/{prof}"]
                    x = np.arange(len(y)) + (1 if prof.startswith("angular") else 0)
                    ax.plot(x, y, ls, color=col, lw=1.2, label=f"{kind}, {name}")
            if fam.startswith("qwen"):
                ax.axvspan(16.5, 23.5, color="grey", alpha=0.15, lw=0)
            ax.set_title(f"{FAMILIES[fam][1]} (solid) vs base (dashed)", fontsize=9)
            ax.set_xlabel(
                "first removed layer" if prof.startswith("angular") else "layer"
            )
            ax.set_ylabel(ylabel, fontsize=8)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(
        "Selector scores by calibration data (grey: Qwen3-8B safety layers 17–23)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_selector_profiles.png", dpi=180)
    plt.show()

    bundle = "selector_check_results.tar.gz"
    with tarfile.open(bundle, "w:gz") as t:
        t.add(OUT, arcname="selector_check")
    print("wrote", bundle, sorted(os.listdir(OUT)))
