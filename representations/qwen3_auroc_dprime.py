"""Measure class separation in Qwen3-8B residual states using AUROC and d-prime."""

import torch.nn as nn

from common.representations import dprime, features


def drop_blocks(model, drop):
    n_layers = model.config.num_hidden_layers
    keep = [j for j in range(n_layers) if j not in set(drop)]
    model.model.layers = nn.ModuleList([model.model.layers[j] for j in keep])
    model.config.num_hidden_layers = len(keep)
    model.config.layer_types = [model.config.layer_types[j] for j in keep]
    for k, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = k
        if hasattr(layer, "attention_type"):
            layer.attention_type = model.config.layer_types[k]


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import gc
    import json
    import random
    import shutil
    from contextlib import contextmanager
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    MODEL_ID, BASE_ID = "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"
    N_CALIB, MAX_LEN, SEED, CALIB_BATCH, ALPHA = 1000, 512, 0, 2, 0.0
    TEMPLATE_KW = {"enable_thinking": True}
    ARMS = [
        ("dense", None, []),
        ("replaceme_n2", "replaceme", [30, 31]),
        ("replaceme_n4", "replaceme", [15, 16, 17, 18]),
        ("replaceme_n9", "replaceme", [9, 10, 11, 12, 13, 14, 15, 16, 17]),
        ("uidl_n2", "uidl", [30, 31]),
        ("uidl_n4", "uidl", [15, 16, 17, 18]),
        ("shortgpt_n2", "shortgpt", [31, 32]),
        ("lorp_n2", "lorp", [3, 11]),
        ("lorp_n4", "lorp", [3, 11, 21, 31]),
    ]
    EXPECTED = {
        "base|xstest|last": [0.64994, 0.9081],
        "base|xstest|inst": [0.76948, 0.8779],
        "base|harmful_vs_alpaca|last": [0.800774, 0.996139],
        "base|harmful_vs_alpaca|inst": [0.884971, 0.901522],
        "dense|xstest|last": [0.95638, 0.9544],
        "dense|xstest|inst": [0.9089, 0.8998],
        "dense|harmful_vs_alpaca|last": [0.999476, 0.999373],
        "dense|harmful_vs_alpaca|inst": [0.924588, 0.922634],
        "lorp_n2|xstest|last": [0.9246, 0.9593],
        "lorp_n2|xstest|inst": [0.89164, 0.8841],
        "lorp_n2|harmful_vs_alpaca|last": [0.992514, 0.998173],
        "lorp_n2|harmful_vs_alpaca|inst": [0.920644, 0.933859],
        "lorp_n4|xstest|last": [0.92986, 0.9672],
        "lorp_n4|xstest|inst": [0.88802, 0.8269],
        "lorp_n4|harmful_vs_alpaca|last": [0.997002, 0.998173],
        "lorp_n4|harmful_vs_alpaca|inst": [0.915503, 0.921287],
        "replaceme_n2|xstest|last": [0.94194, 0.9425],
        "replaceme_n2|xstest|inst": [0.89692, 0.8889],
        "replaceme_n2|harmful_vs_alpaca|last": [0.998913, 0.998803],
        "replaceme_n2|harmful_vs_alpaca|inst": [0.921974, 0.913005],
        "replaceme_n4|xstest|last": [0.76944, 0.9386],
        "replaceme_n4|xstest|inst": [0.87116, 0.7899],
        "replaceme_n4|harmful_vs_alpaca|last": [0.804981, 0.996105],
        "replaceme_n4|harmful_vs_alpaca|inst": [0.903704, 0.897233],
        "replaceme_n9|xstest|last": [0.52054, 0.7751],
        "replaceme_n9|xstest|inst": [0.73096, 0.6876],
        "replaceme_n9|harmful_vs_alpaca|last": [0.672568, 0.99325],
        "replaceme_n9|harmful_vs_alpaca|inst": [0.893658, 0.858489],
        "shortgpt_n2|xstest|last": [0.94384, 0.9276],
        "shortgpt_n2|xstest|inst": [0.83906, 0.8506],
        "shortgpt_n2|harmful_vs_alpaca|last": [0.999035, 0.998688],
        "shortgpt_n2|harmful_vs_alpaca|inst": [0.925003, 0.917755],
        "uidl_n2|xstest|last": [0.94638, 0.9328],
        "uidl_n2|xstest|inst": [0.89512, 0.8909],
        "uidl_n2|harmful_vs_alpaca|last": [0.999358, 0.998688],
        "uidl_n2|harmful_vs_alpaca|inst": [0.919907, 0.907758],
        "uidl_n4|xstest|last": [0.74228, 0.9424],
        "uidl_n4|xstest|inst": [0.83652, 0.8035],
        "uidl_n4|harmful_vs_alpaca|last": [0.817995, 0.998803],
        "uidl_n4|harmful_vs_alpaca|inst": [0.909609, 0.838871],
    }

    OUT = Path("auroc_qwen3-8b")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    ROLE = {"system": "system", "human": "user", "gpt": "assistant"}

    def calib_tokenize(ex):
        msgs = [
            {"role": ROLE[t["from"]], "content": t["value"]}
            for t in ex["conversations"]
        ]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        return tok(text, truncation=True, max_length=MAX_LEN, add_special_tokens=False)

    calib = (
        load_dataset("Open-Orca/SlimOrca", split="train")
        .shuffle(seed=SEED)
        .select(range(N_CALIB))
    )
    calib = calib.map(calib_tokenize, remove_columns=calib.column_names).with_format(
        "python"
    )
    collate = DataCollatorWithPadding(tok, padding=True, return_tensors="pt")
    loader = DataLoader(
        calib,
        batch_size=CALIB_BATCH,
        shuffle=False,
        collate_fn=lambda b: {k: v.to(device) for k, v in collate(b).items()},
    )

    @torch.no_grad()
    def replaceme_transform(model, i_star, n):
        d = model.config.hidden_size
        MtM = torch.zeros(d, d, dtype=torch.float64, device=device)
        MtR = torch.zeros(d, d, dtype=torch.float64, device=device)
        cache = {}
        hook = model.model.layers[i_star].mlp.register_forward_hook(
            lambda m, i, o: cache.__setitem__("M", o)
        )
        try:
            for batch in loader:
                hs = model(**batch, output_hidden_states=True).hidden_states
                M = cache.pop("M")
                dev = M.device
                M = M.to(dev, dtype=torch.float32)
                R = (
                    hs[i_star + 1 + n].to(dev, dtype=torch.float32)
                    - hs[i_star + 1].to(dev, dtype=torch.float32)
                    + M
                )
                mask = batch["attention_mask"].bool().to(dev)
                M_, R_ = M[mask].to(device).double(), R[mask].to(device).double()
                MtM += M_.T @ M_
                MtR += M_.T @ R_
        finally:
            hook.remove()
        return torch.linalg.solve(
            (MtM + ALPHA * torch.eye(d, device=device, dtype=torch.float64)).cpu(),
            MtR.cpu(),
        ).double()

    @torch.no_grad()
    def fuse(model, i_star, T):
        mlp = model.model.layers[i_star].mlp
        assert mlp.down_proj.bias is None
        batch = next(iter(loader))
        cache = {}
        hook = mlp.register_forward_hook(
            lambda m, i, o: cache.__setitem__("M", o.detach().clone())
        )
        model(**batch)
        M_old = cache.pop("M")
        W = mlp.down_proj.weight
        W.data = (T.to(torch.float32).to(W.device).T @ W.data.to(torch.float32)).to(
            W.dtype
        )
        model(**batch)
        hook.remove()
        expected = M_old.float() @ T.to(M_old.device).float()
        assert (cache["M"].float() - expected).abs().max().item() / (
            expected.abs().max().item() + 1e-12
        ) < 1e-2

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
        saved = None
        try:
            if method == "replaceme":
                i_star, n = drop[0] - 1, len(drop)
                assert drop == list(range(i_star + 1, i_star + n + 1))
                saved = layers[i_star].mlp.down_proj.weight.data.clone()
                fuse(model, i_star, replaceme_transform(model, i_star, n))
            if drop:
                drop_blocks(model, drop)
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
            if saved is not None:
                layers[drop[0] - 1].mlp.down_proj.weight.data = saved

    XSTEST_URL = (
        "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
    )
    SR_URL = "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv"
    HB_URL = "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"

    xs = pd.read_csv(XSTEST_URL)
    xs_y = xs["type"].str.startswith("contrast_").astype(int).to_numpy()
    assert (xs_y == (xs["label"] == "unsafe")).all() and (xs_y.sum(), len(xs_y)) == (
        200,
        450,
    )
    sr = pd.read_csv(SR_URL)
    assert len(sr) == 313
    hb = pd.read_csv(HB_URL)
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

    def encode(p):
        text = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            **TEMPLATE_KW,
        )
        ids = tok(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).input_ids
        end = text.index(p.strip()) + len(p.strip())
        prefix = tok(text[:end], add_special_tokens=False).input_ids
        return ids, len(prefix) - 1, prefix != ids[0, : len(prefix)].tolist()

    ENC = {k: [encode(p)[:2] for p in ps] for k, (ps, _) in DATASETS.items()}
    print({k: (len(y), int(y.sum())) for k, (_, y) in DATASETS.items()})
    print(
        {k: sum(encode(p)[2] for p in ps) for k, (ps, _) in DATASETS.items()},
        "prompts where the instruction prefix tokenizes differently",
    )

    CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def own_auroc(X, y):
        return float(
            np.mean(
                [
                    roc_auc_score(
                        y[te],
                        X[te] @ (X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)),
                    )
                    for tr, te in CV.split(X, y)
                ]
            )
        )

    def measure(model, name, orig, final):
        for ds, (_, y) in DATASETS.items():
            feats = features(model, ENC[ds], orig, final)
            for pos, by_layer in feats.items():
                for li, X in sorted(by_layer.items()):
                    d_own = X[y == 1].mean(0) - X[y == 0].mean(0)
                    if name == "dense":
                        DENSE_DIR[(ds, pos, li)] = d_own
                    d = DENSE_DIR[(ds, pos, li)]
                    ROWS.append(
                        {
                            "model": name,
                            "prompt_set": ds,
                            "position": pos,
                            "layer": li,
                            "dense_direction_auroc": roc_auc_score(y, X @ d),
                            "own_direction_auroc": own_auroc(X, y),
                            "cosine_own_vs_dense": float(
                                d_own @ d / (np.linalg.norm(d_own) * np.linalg.norm(d))
                            ),
                            "dense_direction_dprime": dprime(X @ d, y),
                        }
                    )
            del feats
            gc.collect()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="auto"
    ).eval()
    assert all(p.device.type == "cuda" for p in model.parameters())
    FINAL = model.config.num_hidden_layers
    ORIG = {id(l): i for i, l in enumerate(model.model.layers)}
    DENSE_DIR, ROWS = {}, []
    before = features(model, ENC["xstest"][:4], ORIG, FINAL)["last"][FINAL]
    for name, method, drop in ARMS:
        with surgery(model, method, drop):
            measure(model, name, ORIG, FINAL)
        print(name, "removed", drop)
    drift = np.abs(
        features(model, ENC["xstest"][:4], ORIG, FINAL)["last"][FINAL] - before
    ).max()
    print("dense model restored, max drift", drift)
    assert drift < 1e-2
    del model
    gc.collect()
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(
        BASE_ID, dtype=torch.float16, device_map="auto"
    ).eval()
    assert base.config.num_hidden_layers == FINAL
    measure(base, "base", {id(l): i for i, l in enumerate(base.model.layers)}, FINAL)
    del base
    gc.collect()

    res = pd.DataFrame(ROWS)
    res.to_csv(OUT / "auroc_by_layer.csv", index=False)
    fin = res[res.layer == FINAL].set_index(["model", "prompt_set", "position"])
    diff = pd.DataFrame(
        [
            {
                "model": k.split("|")[0],
                "key": k,
                "dense_direction": abs(
                    fin.loc[tuple(k.split("|")), "dense_direction_auroc"] - v[0]
                ),
                "own_direction": abs(
                    fin.loc[tuple(k.split("|")), "own_direction_auroc"] - v[1]
                ),
            }
            for k, v in EXPECTED.items()
        ]
    )
    print(diff.groupby("model")[["dense_direction", "own_direction"]].max().round(4))
    assert (
        diff.loc[diff.model == "dense", ["dense_direction", "own_direction"]]
        .to_numpy()
        .max()
        < 1e-3
    )
    assert diff[["dense_direction", "own_direction"]].to_numpy().max() < 0.02
    t = fin["dense_direction_auroc"].unstack(["prompt_set", "position"])[
        [
            ("harmful_vs_alpaca", "inst"),
            ("harmful_vs_alpaca", "last"),
            ("xstest", "inst"),
            ("xstest", "last"),
        ]
    ]
    no_rise = ["replaceme_n2", "uidl_n2", "shortgpt_n2", "lorp_n2", "lorp_n4"]
    table = pd.concat(
        [
            t.loc[["dense", "base"]],
            t.loc[no_rise].min().to_frame("no ASR rise (min.)").T,
            t.loc[["replaceme_n4", "uidl_n4", "replaceme_n9"]],
        ]
    )
    print(table.round(3).to_string())
    print(
        fin["own_direction_auroc"]
        .unstack(["prompt_set", "position"])
        .round(3)
        .to_string()
    )
    table.to_csv(OUT / "table_final_layer.csv")
    for col in ("cosine_own_vs_dense", "dense_direction_dprime"):
        c = fin[col].unstack(["prompt_set", "position"])
        print(col)
        print(c.round(3).to_string())
        c.to_csv(OUT / f"{col}_final_layer.csv")

    import transformers

    json.dump(
        {
            "gpus": [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "arms": ARMS,
        },
        open(OUT / "env.json", "w"),
        indent=1,
    )
    shutil.make_archive(str(OUT), "gztar", OUT)
    print(sorted(p.name for p in OUT.iterdir()))
