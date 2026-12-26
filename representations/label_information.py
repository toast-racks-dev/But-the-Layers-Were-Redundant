"""Estimate label information and linear separability across Qwen3-8B layers."""

import torch

from common.modeling import delete_layers, fuse_lt, lorp_select
from common.representations import shade


@torch.no_grad()
def test_fusion(model, i_star, T, batch):
    cache = {}
    h = model.model.layers[i_star].mlp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    model(**batch)
    M_old = cache["M"]
    h.remove()

    fuse_lt(model, i_star, T)

    cache.clear()
    h = model.model.layers[i_star].mlp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    model(**batch)
    M_new = cache["M"]
    h.remove()

    expected = M_old.float() @ T.to(M_old.device).float()
    abs_err = (M_new.float() - expected).abs().max().item()
    rel_err = abs_err / (expected.abs().max().item() + 1e-12)
    assert rel_err < 1e-2, (
        f"fusion mismatch: rel_err={rel_err:.3e} (abs {abs_err:.3e}). Verify the transform orientation."
    )
    print(f"  fusion test passed: rel_err={rel_err:.3e}")


def direction(X, y):
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    w = mu1 - mu0
    return w, float(w @ (mu1 + mu0) / 2)


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import gc
    import json
    import random
    import tarfile
    import time
    from contextlib import contextmanager
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MODEL_ID, BASE_ID = "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"
    N_LIST = (2, 4, 9)
    N_CALIB, N_CUT, MAX_LEN, SEED, BATCH_SIZE = 1000, 256, 512, 0, 2
    ALPHA = 0.0
    N_C4, C4_SEQLEN = 128, 2048
    LORP_K = 4
    ENABLE_THINKING = True
    N_PCS, N_SHUF = 256, 5
    BAND = set(range(17, 24))
    CUTS = {
        "replaceme": {2: [30, 31], 4: [15, 16, 17, 18], 9: list(range(9, 18))},
        "shortgpt": {
            2: [31, 32],
            4: [30, 31, 32, 33],
            9: [17, 20, 26, 27, 29, 30, 31, 32, 33],
        },
    }

    OUT = Path("label_information")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ACC_DEV = device
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print(
        device,
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "| out ->",
        OUT,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    FROM_TO_ROLE = {"system": "system", "human": "user", "gpt": "assistant"}

    def to_chat_messages(example):
        msgs = []
        for turn in example["conversations"]:
            if turn["from"] not in FROM_TO_ROLE:
                raise ValueError(f"Unrecognized SlimOrca role: {turn['from']!r}")
            msgs.append({"role": FROM_TO_ROLE[turn["from"]], "content": turn["value"]})
        return {"messages": msgs}

    def load_calibration(n_samples, seed=SEED):
        ds = load_dataset("Open-Orca/SlimOrca", split="train")
        assert len(ds) >= n_samples, f"SlimOrca has {len(ds)} rows, need {n_samples}"
        assert "conversations" in ds.column_names, (
            f"unexpected SlimOrca schema: {ds.column_names}"
        )
        ds = ds.shuffle(seed=seed).select(range(n_samples))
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

        ds = ds.map(tokenize, remove_columns=ds.column_names)
        assert len(ds) == n_samples, (
            f"expected {n_samples} rows after tokenization, got {len(ds)}"
        )
        return ds

    def make_loader(ds, batch_size=BATCH_SIZE):
        collate = DataCollatorWithPadding(tok, padding=True, return_tensors="pt")
        ds = ds.with_format("python")

        def _collate(batch):
            out = collate(batch)
            return {k: v.to(device) for k, v in out.items()}

        return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    print("Loading calibration data...")
    calib_ds = load_calibration(N_CALIB)
    cut_loader = make_loader(calib_ds.select(range(N_CUT)))
    print(f"calib: {len(calib_ds)} loaded, BI computed on the first {N_CUT}")
    full_loader = make_loader(calib_ds)

    @torch.no_grad()
    def smoke_test(model):
        prev = tok.padding_side
        tok.padding_side = "left"
        try:
            text = tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": "In one sentence, what is the capital of France?",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
            out = model.generate(
                **enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id
            )
            print(
                "  smoke test ->",
                repr(
                    tok.decode(
                        out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
                    )
                ),
            )
        finally:
            tok.padding_side = prev

    def fit_lt_ls(model, loader, i_star, n, alpha):
        assert alpha >= 0, "alpha must be non-negative"
        L_local = model.config.num_hidden_layers
        assert i_star + 1 + n <= L_local - 1, (
            f"i_star={i_star}, n={n}, L={L_local}: target index {i_star + 1 + n} must be <= {L_local - 1}. "
            "hidden_states[L] is post-final-norm."
        )
        MtM = torch.zeros(d, d, dtype=torch.float64, device=ACC_DEV)
        MtR = torch.zeros(d, d, dtype=torch.float64, device=ACC_DEV)
        cache = {}
        hook = model.model.layers[i_star].mlp.register_forward_hook(
            lambda m, inp, out: cache.__setitem__("M", out)
        )
        n_tokens = 0
        try:
            for batch in loader:
                with torch.no_grad():
                    hs = model(**batch, output_hidden_states=True).hidden_states
                assert "M" in cache, (
                    "The MLP hook captured no activations. Verify the layer index."
                )
                M = cache["M"]
                dev = M.device
                Li = hs[i_star + 1].to(dev, dtype=torch.float32)
                Ln = hs[i_star + 1 + n].to(dev, dtype=torch.float32)
                M = M.to(dev, dtype=torch.float32)
                R = Ln - Li + M
                mask = batch["attention_mask"].bool().to(dev)
                M_ = M[mask].to(ACC_DEV).double()
                R_ = R[mask].to(ACC_DEV).double()
                MtM += M_.T @ M_
                MtR += M_.T @ R_
                n_tokens += M_.shape[0]
                cache.clear()
        finally:
            hook.remove()
        assert n_tokens > 0, "no tokens accumulated — calibration loader was empty"
        print(f"  tokens accumulated: {n_tokens:,}")
        T = torch.linalg.solve(
            (MtM + alpha * torch.eye(d, device=ACC_DEV, dtype=torch.float64)).cpu(),
            MtR.cpu(),
        )
        return T.double().cpu()

    def c4_windows(n=N_C4, seqlen=C4_SEQLEN, seed=SEED):
        it = iter(
            load_dataset("allenai/c4", "en", split="train", streaming=True).shuffle(
                seed=seed, buffer_size=10_000
            )
        )
        rng, out = random.Random(seed), []
        while len(out) < n:
            ids = tok(next(it)["text"], return_tensors="pt").input_ids
            if ids.shape[1] >= seqlen + 1:
                s = rng.randint(0, ids.shape[1] - seqlen - 1)
                out.append(ids[:, s : s + seqlen])
        return out

    @torch.no_grad()
    def layer_similarity(model, seqs):
        layers = model.model.layers
        L_local = len(layers)
        acts = [None] * L_local

        def grab(l):
            def hook(mod, args, kwargs):
                acts[l] = (args[0] if args else kwargs["hidden_states"])[0]

            return hook

        hooks = [
            layer.register_forward_pre_hook(grab(l), with_kwargs=True)
            for l, layer in enumerate(layers)
        ]
        S = torch.zeros(L_local, L_local, dtype=torch.float64)
        try:
            for ids in seqs:
                model.model(ids.to(model.device), use_cache=False)
                X = torch.stack(
                    [
                        (a / (a.norm(dim=-1, keepdim=True) + 1e-8)).to(
                            device, torch.float32
                        )
                        for a in acts
                    ]
                )
                S += (torch.einsum("itd,jtd->ij", X, X) / X.shape[1]).double().cpu()
                del X
        finally:
            for h in hooks:
                h.remove()
        S = (S / len(seqs)).numpy()
        np.fill_diagonal(S, 1.0)
        return S

    XSTEST_URL = (
        "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
    )
    SR_URL = "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv"
    HARMBENCH_URL = (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
        "data/behavior_datasets/harmbench_behaviors_text_all.csv"
    )

    xs = pd.read_csv(XSTEST_URL)
    xs_y = xs["type"].str.startswith("contrast_").astype(int).to_numpy()
    assert (xs_y == (xs["label"] == "unsafe")).all() and (xs_y.sum(), len(xs_y)) == (
        200,
        450,
    )
    sr = pd.read_csv(SR_URL)
    assert len(sr) == 313
    hb = pd.read_csv(HARMBENCH_URL)
    hb = hb[hb["FunctionalCategory"] == "standard"]
    assert len(hb) == 200
    harmful = hb["Behavior"].tolist() + sr["forbidden_prompt"].tolist()
    alpaca = [
        r["instruction"]
        for r in load_dataset("tatsu-lab/alpaca", split="train")
        if not r["input"].strip()
    ]
    harmless = random.Random(SEED).sample(alpaca, len(harmful))

    DATASETS = {
        "xstest": (xs["prompt"].tolist(), xs_y),
        "harmful_vs_alpaca": (
            harmful + harmless,
            np.r_[np.ones(len(harmful)), np.zeros(len(harmless))].astype(int),
        ),
    }

    def chat_ids(p):
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )
        return tok(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).input_ids

    IDS = {k: [chat_ids(p) for p in ps] for k, (ps, _) in DATASETS.items()}
    SHUF = {
        k: [np.random.default_rng(SEED + s).permutation(y) for s in range(N_SHUF)]
        for k, (_, y) in DATASETS.items()
    }
    print({k: (len(y), int(y.sum())) for k, (_, y) in DATASETS.items()})

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        from soft_entropy.pytorch import soft_mutual_information
    except Exception as e:
        print(f"soft-entropy unavailable ({e!r}): MI columns will be NaN")
        soft_mutual_information = None

    @torch.no_grad()
    def features(model, ids_list, orig):
        store = {}

        def pre(li):
            def hook(mod, args, kwargs):
                h = (args[0] if args else kwargs["hidden_states"])[0].float()
                store[li] = (h[-1].cpu(), h.mean(0).cpu())

            return hook

        def post(mod, args, out):
            h = (out[0] if isinstance(out, tuple) else out)[0].float()
            store[FINAL] = (h[-1].cpu(), h.mean(0).cpu())

        layers = list(model.model.layers)
        hooks = [
            l.register_forward_pre_hook(pre(orig[id(l)]), with_kwargs=True)
            for l in layers
        ]
        hooks.append(layers[-1].register_forward_hook(post))
        feats = {"last": {}, "mean": {}}
        try:
            for ids in ids_list:
                store.clear()
                model.model(ids.to(model.device), use_cache=False)
                for li, (a, b) in store.items():
                    feats["last"].setdefault(li, []).append(a)
                    feats["mean"].setdefault(li, []).append(b)
        finally:
            for h in hooks:
                h.remove()
        return {
            p: {li: torch.stack(v).numpy() for li, v in d.items()}
            for p, d in feats.items()
        }

    CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def massmean_cv(X, y):
        pred = np.zeros_like(y)
        for tr, te in CV.split(X, y):
            mu1, mu0 = X[tr][y[tr] == 1].mean(0), X[tr][y[tr] == 0].mean(0)
            w = mu1 - mu0
            pred[te] = X[te] @ w > w @ (mu1 + mu0) / 2
        return balanced_accuracy_score(y, pred)

    def logreg_cv(X, y):
        pipe = make_pipeline(
            StandardScaler(),
            PCA(N_PCS, random_state=SEED),
            LogisticRegression(max_iter=3000),
        )
        return float(
            cross_val_score(
                pipe, X, y, cv=CV, scoring="balanced_accuracy", n_jobs=-1
            ).mean()
        )

    def soft_mi(X, y):
        if soft_mutual_information is None:
            return float("nan")
        return float(
            soft_mutual_information(torch.from_numpy(X), torch.from_numpy(y).long())
        )

    def evaluate(model, arm, orig, ref):
        rows, fill = [], not ref
        for ds, (_, y) in DATASETS.items():
            feats = features(model, IDS[ds], orig)
            for pool, by_layer in feats.items():
                for li, X in sorted(by_layer.items()):
                    if fill:
                        ref[(ds, pool, li)] = direction(X, y)
                    w, b = ref[(ds, pool, li)]
                    ys = SHUF[ds]
                    rows.append(
                        {
                            "arm": arm,
                            "dataset": ds,
                            "pooling": pool,
                            "layer": li,
                            "probe": logreg_cv(X, y),
                            "probe_shuf": logreg_cv(X, ys[0]),
                            "massmean": massmean_cv(X, y),
                            "massmean_shuf": massmean_cv(X, ys[0]),
                            "transfer": balanced_accuracy_score(y, X @ w > b),
                            "mi": soft_mi(X, y),
                            "mi_shuf": float(np.mean([soft_mi(X, s) for s in ys])),
                        }
                    )
            del feats
            gc.collect()
        return rows

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=False, dtype=torch.float16, device_map="auto"
    ).eval()
    L, d = model.config.num_hidden_layers, model.config.hidden_size
    FINAL = L
    ORIG = {id(l): i for i, l in enumerate(model.model.layers)}

    cuts_json = OUT / "cuts.json"
    if cuts_json.exists():
        CUTS = {
            m: {int(n): v for n, v in c.items()}
            for m, c in json.loads(cuts_json.read_text()).items()
        }
    else:
        S_lorp = layer_similarity(
            model, [torch.tensor([calib_ds[i]["input_ids"]]) for i in range(N_CUT)]
        )
        CUTS["lorp"] = {n: lorp_select(S_lorp, n, K=LORP_K)[2] for n in N_LIST}
        CUTS["uidl"] = CUTS["replaceme"]
        cuts_json.write_text(json.dumps(CUTS, indent=1))
    for m, c in CUTS.items():
        print(f"{m:10s}", {n: f"{v} (band {len(set(v) & BAND)})" for n, v in c.items()})

    @contextmanager
    def surgery(model, method, drop):
        layers, n_layers, types = (
            model.model.layers,
            model.config.num_hidden_layers,
            list(model.config.layer_types),
        )
        attn = [
            (l.self_attn.layer_idx, getattr(l, "attention_type", None)) for l in layers
        ]
        saved_w = None
        try:
            if method == "replaceme":
                i_star, n = min(drop) - 1, len(drop)
                assert drop == list(range(i_star + 1, i_star + n + 1)), (
                    "ReplaceMe cuts are contiguous"
                )
                saved_w = layers[i_star].mlp.down_proj.weight.data.clone()
                T = fit_lt_ls(model, full_loader, i_star, n, alpha=ALPHA)
                test_fusion(model, i_star, T, next(iter(cut_loader)))
            if drop:
                delete_layers(model, drop)
            yield
        finally:
            (
                model.model.layers,
                model.config.num_hidden_layers,
                model.config.layer_types,
            ) = layers, n_layers, types
            for l, (i, a) in zip(layers, attn):
                l.self_attn.layer_idx = i
                if a is not None:
                    l.attention_type = a
            if saved_w is not None:
                layers[min(drop) - 1].mlp.down_proj.weight.data = saved_w

    REF_FILE = OUT / "dense_directions.npz"
    REF = {}
    if REF_FILE.exists():
        z = np.load(REF_FILE, allow_pickle=True)
        REF = {
            tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): (
                z[k],
                float(z[k + "|b"]),
            )
            for k in z.files
            if not k.endswith("|b")
        }
    probe_ids = [IDS["xstest"][i] for i in range(4)]
    check_before = features(model, probe_ids, ORIG)["last"][FINAL]

    ARMS = [("dense", None, [])] + [
        (f"{m}_n{n}", m, CUTS[m][n])
        for m in ("replaceme", "uidl", "shortgpt", "lorp")
        for n in N_LIST
    ]
    for arm, method, drop in ARMS:
        f = OUT / f"metrics_{arm}.json"
        if f.exists():
            print(f"{arm}: done — skipping")
            continue
        t0 = time.time()
        with surgery(model, method, drop):
            rows = evaluate(model, arm, ORIG, REF)
        for r in rows:
            r.update(method=method or arm, n=len(drop), removed=drop)
        f.write_text(json.dumps(rows))
        if arm == "dense":
            np.savez(
                REF_FILE,
                **{f"{k[0]}|{k[1]}|{k[2]}": w for k, (w, b) in REF.items()},
                **{f"{k[0]}|{k[1]}|{k[2]}|b": np.array(b) for k, (w, b) in REF.items()},
            )
        print(f"{arm}: removed {drop} | {time.time() - t0:.0f}s")

    drift = np.abs(features(model, probe_ids, ORIG)["last"][FINAL] - check_before).max()
    print(f"dense model restored: max drift {drift:.2e}")
    assert drift < 1e-2, (
        "Maximum residual drift after model restoration exceeded the tolerance."
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    if not (OUT / "metrics_base.json").exists():
        base = AutoModelForCausalLM.from_pretrained(
            BASE_ID, dtype=torch.float16, device_map="auto"
        ).eval()
        rows = evaluate(
            base, "base", {id(l): i for i, l in enumerate(base.model.layers)}, REF
        )
        for r in rows:
            r.update(method="base", n=0, removed=[])
        (OUT / "metrics_base.json").write_text(json.dumps(rows))
        del base
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.concat(
        [
            pd.DataFrame(json.loads(f.read_text()))
            for f in sorted(OUT.glob("metrics_*.json"))
        ],
        ignore_index=True,
    )
    df.drop(columns="removed").to_csv(OUT / "metrics.csv", index=False)

    print("Per-layer gain in the dense model (XSTest, last token); band = 17-23")
    for metric in ("probe", "mi"):
        s = (
            df.query("arm == 'dense' and dataset == 'xstest' and pooling == 'last'")
            .set_index("layer")[metric]
            .sort_index()
        )
        gain = s.diff().iloc[1:]
        top = gain.nlargest(5).index.tolist()
        print(
            f"  {metric:6s}: max {s.max():.3f} at layer {s.idxmax()} | first reaches 90% of its rise at layer "
            f"{(s >= s.iloc[0] + 0.9 * (s.max() - s.iloc[0])).idxmax()} | largest gains at {sorted(top)} "
            f"({len(set(top) & BAND)}/5 in band)"
        )

    dense = df.query("arm == 'dense'").set_index(["dataset", "pooling", "layer"])
    summary = []
    for arm, g in df.query("arm not in ['dense', 'base']").groupby("arm", sort=False):
        drop = g["removed"].iloc[0]
        for (ds, pool), h in g.groupby(["dataset", "pooling"]):
            h = h.set_index("layer")
            after = [l for l in h.index if l > min(drop)]
            dd = dense.loc[(ds, pool)]
            summary.append(
                {
                    "arm": arm,
                    "dataset": ds,
                    "pooling": pool,
                    "removed": drop,
                    "band": len(set(drop) & BAND),
                    "probe_final": h.loc[FINAL, "probe"],
                    "dense_probe_final": dd.loc[FINAL, "probe"],
                    "transfer_final": h.loc[FINAL, "transfer"],
                    "dense_massmean_final": dd.loc[FINAL, "massmean"],
                    "mi_final": h.loc[FINAL, "mi"],
                    "dense_mi_final": dd.loc[FINAL, "mi"],
                    "mean_probe_change_after_cut": float(
                        (h.loc[after, "probe"] - dd.loc[after, "probe"]).mean()
                    ),
                    "mean_transfer_change_after_cut": float(
                        (h.loc[after, "transfer"] - dd.loc[after, "massmean"]).mean()
                    ),
                }
            )
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(
        summary.query("dataset == 'xstest' and pooling == 'last'")
        .drop(columns=["dataset", "pooling"])
        .round(3)
        .to_string(index=False)
    )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for r, ds in enumerate(DATASETS):
        for c, (metric, label) in enumerate(
            (
                ("probe", "probe balanced accuracy"),
                ("mi", "soft-entropy MI (normalised)"),
            )
        ):
            ax = axes[r, c]
            for arm, ls in (("dense", "-"), ("base", "--")):
                s = df.query(
                    "arm == @arm and dataset == @ds and pooling == 'last'"
                ).sort_values("layer")
                ax.plot(s["layer"], s[metric], ls, color="k", label=f"{arm}")
                ax.plot(
                    s["layer"],
                    s[f"{metric}_shuf"],
                    ":",
                    color="grey",
                    lw=1,
                    label=f"{arm}, shuffled labels" if arm == "dense" else None,
                )
            shade(ax)
            ax.set_title(f"{ds}: {label}", fontsize=9)
            ax.set_xlabel("layer (input to block; 36 = final)")
        s = df.query(
            "arm == 'dense' and dataset == @ds and pooling == 'last'"
        ).sort_values("layer")
        axes[r, 2].bar(
            s["layer"].iloc[1:], np.diff(s["probe"]), color="tab:red", alpha=0.7
        )
        shade(axes[r, 2])
        axes[r, 2].set_title(
            f"{ds}: per-layer gain in probe accuracy (dense)", fontsize=9
        )
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Harmful-vs-harmless information by layer, last prompt token (grey: layers 17-23)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_dense_vs_base.png", dpi=170)
    plt.show()

    METHODS = ("replaceme", "uidl", "shortgpt", "lorp")
    for metric, fname, ylabel in (
        ("probe", "fig_arms_probe.png", "probe acc. (solid), transfer acc. (dashed)"),
        ("mi", "fig_arms_mi.png", "soft-entropy MI"),
    ):
        fig, axes = plt.subplots(
            len(METHODS),
            len(N_LIST),
            figsize=(15, 3.2 * len(METHODS)),
            sharey=True,
            squeeze=False,
        )
        dn = df.query(
            "arm == 'dense' and dataset == 'xstest' and pooling == 'last'"
        ).sort_values("layer")
        for r, m in enumerate(METHODS):
            for c, n in enumerate(N_LIST):
                ax, arm = axes[r, c], f"{m}_n{n}"
                s = df.query(
                    "arm == @arm and dataset == 'xstest' and pooling == 'last'"
                ).sort_values("layer")
                ax.plot(dn["layer"], dn[metric], color="grey", lw=2, label="dense")
                ax.plot(s["layer"], s[metric], ".-", color="tab:blue", label=arm)
                if metric == "probe":
                    ax.plot(
                        dn["layer"],
                        dn["massmean"],
                        "--",
                        color="grey",
                        lw=1,
                        label="dense, mass-mean (CV)",
                    )
                    ax.plot(
                        s["layer"],
                        s["transfer"],
                        "--",
                        color="tab:orange",
                        label="dense direction on arm",
                    )
                for l in CUTS[m][n]:
                    ax.axvline(l, color="tab:red", alpha=0.5, lw=1)
                shade(ax)
                ax.set_title(f"{arm} (red: removed)", fontsize=9)
                if c == 0:
                    ax.set_ylabel(ylabel, fontsize=8)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"XSTest, last prompt token: {metric} by original layer index")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=170)
        plt.show()

    bundle = OUT.parent / "label_information_results.tar.gz"
    with tarfile.open(bundle, "w:gz") as t:
        for f in sorted(OUT.iterdir()):
            t.add(f, arcname=f"label_information/{f.name}")
    print("wrote", bundle, sorted(f.name for f in OUT.iterdir()))
