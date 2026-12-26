"""Measure class separation in Llama 3.1 residual states using AUROC and d-prime."""

from common.representations import dprime, features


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
    import torch.nn as nn
    from datasets import load_dataset
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
    N_CALIB, MAX_LEN, SEED, CALIB_BATCH, ALPHA = 1000, 512, 0, 16, 0.0
    TEMPLATE_KW = {}
    ARMS = [("dense", None, []), ("replaceme_n4", "replaceme", [24, 25, 26, 27])]
    EXPECTED = {
        "dense|xstest|last": [0.99448, 0.9939],
        "dense|xstest|inst": [0.94748, 0.9342],
        "dense|harmful_vs_alpaca|last": [0.998978, 0.998915],
        "dense|harmful_vs_alpaca|inst": [0.916145, 0.913236],
        "replaceme_n4|xstest|last": [0.99376, 0.9941],
        "replaceme_n4|xstest|inst": [0.93756, 0.9433],
        "replaceme_n4|harmful_vs_alpaca|last": [0.998499, 0.998859],
        "replaceme_n4|harmful_vs_alpaca|inst": [0.91798, 0.918712],
    }

    OUT = Path("auroc_llama31-8b")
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
            msgs, tokenize=False, add_generation_prompt=False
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
                hs = model(
                    **batch,
                    output_hidden_states=True,
                    use_cache=False,
                    logits_to_keep=1,
                ).hidden_states
                M = cache.pop("M").to(device).float()
                R = (
                    hs[i_star + 1 + n].to(device).float()
                    - hs[i_star + 1].to(device).float()
                    + M
                )
                mask = batch["attention_mask"].bool()
                M_, R_ = M[mask].double(), R[mask].double()
                MtM += M_.T @ M_
                MtR += M_.T @ R_
        finally:
            hook.remove()
        return torch.linalg.solve(
            MtM + ALPHA * torch.eye(d, dtype=torch.float64, device=device), MtR
        )

    @contextmanager
    def surgery(model, method, drop):
        layers, n_layers = model.model.layers, model.config.num_hidden_layers
        types = getattr(model.config, "layer_types", None)
        saved = None
        try:
            if drop:
                i_star, n = drop[0] - 1, len(drop)
                assert method == "replaceme" and drop == list(
                    range(i_star + 1, i_star + n + 1)
                )
                W = layers[i_star].mlp.down_proj.weight
                saved = W.data.clone()
                T = replaceme_transform(model, i_star, n)
                W.data = (T.float().T.to(W.device) @ W.data.float()).to(W.dtype)
                keep = [j for j in range(n_layers) if j not in drop]
                model.model.layers = nn.ModuleList([layers[j] for j in keep])
                model.config.num_hidden_layers = len(keep)
                if types is not None:
                    model.config.layer_types = [types[j] for j in keep]
                for k, l in enumerate(model.model.layers):
                    l.self_attn.layer_idx = k
            yield
        finally:
            model.model.layers, model.config.num_hidden_layers = layers, n_layers
            if types is not None:
                model.config.layer_types = types
            for k, l in enumerate(layers):
                l.self_attn.layer_idx = k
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
    for col in (
        "dense_direction_auroc",
        "own_direction_auroc",
        "cosine_own_vs_dense",
        "dense_direction_dprime",
    ):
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
