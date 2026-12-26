"""Prune Qwen3-8B attention and MLP channels at matched parameter budgets."""

import gc
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common.modeling import (
    _attn_geometry,
    _new_param,
    collect_flap_stats,
    count_params,
    linear_param_total,
    standardise,
)

HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)

XSTEST_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
)

SR_BASE = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/"
    "strongreject_dataset/"
)


def params_per_block(model):
    return sum(p.numel() for p in model.model.layers[0].parameters())


@torch.no_grad()
def flap_scores(model, stats):
    n_heads, n_kv, n_rep, hd, hidden = _attn_geometry(model)
    attn_rows, mlp_rows = [], []
    for i, layer in enumerate(model.model.layers):
        w_o = layer.self_attn.o_proj.weight.float().pow(2).sum(0).cpu()
        w_d = layer.mlp.down_proj.weight.float().pow(2).sum(0).cpu()
        attn_rows.append((stats[(i, "attn")]["var"] * w_o) ** 2)
        mlp_rows.append(stats[(i, "mlp")]["var"] * w_d)
    attn = standardise(torch.stack(attn_rows).double())
    attn = attn.reshape(len(attn_rows), n_kv, n_rep * hd).mean(dim=2)
    mlp = standardise(torch.stack(mlp_rows).double())
    assert torch.isfinite(attn).all() and torch.isfinite(mlp).all(), (
        "NaN/inf in FLAP scores"
    )
    return attn, mlp


@torch.no_grad()
def make_flap_plan(model, stats, target_params, bias=True):
    layers = model.model.layers
    L = len(layers)
    n_heads, n_kv, n_rep, hd, hidden = _attn_geometry(model)
    inter = layers[0].mlp.down_proj.in_features
    group_params = (2 * n_rep * hd + 2 * hd) * hidden
    chan_params = 3 * hidden
    lin_total = linear_param_total(model)
    assert lin_total == L * (n_kv * group_params + inter * chan_params), (
        "unexpected block shapes"
    )

    attn_s, mlp_s = flap_scores(model, stats)
    scores = torch.cat([attn_s.reshape(-1), mlp_s.reshape(-1)])
    cost = torch.cat(
        [
            torch.full((attn_s.numel(),), float(group_params), dtype=torch.float64),
            torch.full((mlp_s.numel(),), float(chan_params), dtype=torch.float64),
        ]
    )
    order = torch.argsort(scores, descending=True, stable=True)
    kept_lin = torch.cat(
        [torch.zeros(1, dtype=torch.float64), torch.cumsum(cost[order], 0)]
    )
    fixed = count_params(model) - lin_total + (2 * L * hidden if bias else 0)
    k = int(torch.argmin((fixed + kept_lin - target_params).abs()))
    keep = torch.zeros(scores.numel(), dtype=torch.bool)
    keep[order[:k]] = True
    attn_keep = keep[: attn_s.numel()].reshape(L, n_kv)
    mlp_keep = keep[attn_s.numel() :].reshape(L, inter)
    if not (attn_keep.any(1).all() and mlp_keep.any(1).all()):
        raise RuntimeError(
            "FLAP would remove a whole attention or MLP module in some block; "
            "Qwen3's attention cannot run with zero heads. Lower the ratio."
        )

    attn_bias, mlp_bias = [], []
    for i, layer in enumerate(layers):
        ch = ~attn_keep[i].repeat_interleave(n_rep * hd)
        w = layer.self_attn.o_proj.weight.float().cpu()
        attn_bias.append(
            w[:, ch] @ stats[(i, "attn")]["mean"][ch] if bias else torch.zeros(hidden)
        )
        ch = ~mlp_keep[i]
        w = layer.mlp.down_proj.weight.float().cpu()
        mlp_bias.append(
            w[:, ch] @ stats[(i, "mlp")]["mean"][ch] if bias else torch.zeros(hidden)
        )

    predicted = int(fixed + kept_lin[k])
    return {
        "attn_keep": attn_keep,
        "mlp_keep": mlp_keep,
        "attn_bias": torch.stack(attn_bias),
        "mlp_bias": torch.stack(mlp_bias),
        "meta": {
            "method": "FLAP (AL-AM, WIFV, bias compensation)",
            "bias": bias,
            "target_params": int(target_params),
            "predicted_params": predicted,
            "threshold_score": float(scores[order[k - 1]]) if k > 0 else None,
            "group_cost_over_channel_cost": group_params / chan_params,
            "equivalent_flap_ratio_p": 1 - float(kept_lin[k]) / lin_total,
            "n_rep": n_rep,
            "head_dim": hd,
            "n_kv_heads": n_kv,
            "intermediate": inter,
            "calib_tokens_per_module": int(stats[(0, "attn")]["n"]),
        },
    }


@torch.no_grad()
def apply_flap_plan(model, plan):
    n_heads, n_kv, n_rep, hd, hidden = _attn_geometry(model)
    for i, layer in enumerate(model.model.layers):
        att, mlp = layer.self_attn, layer.mlp
        g = plan["attn_keep"][i]
        q_idx = (
            torch.nonzero(g.repeat_interleave(n_rep * hd))
            .squeeze(1)
            .to(att.q_proj.weight.device)
        )
        kv_idx = (
            torch.nonzero(g.repeat_interleave(hd))
            .squeeze(1)
            .to(att.k_proj.weight.device)
        )
        for lin, idx in (
            (att.q_proj, q_idx),
            (att.k_proj, kv_idx),
            (att.v_proj, kv_idx),
        ):
            lin.weight = _new_param(lin.weight[idx], lin.weight)
            if lin.bias is not None:
                lin.bias = _new_param(lin.bias[idx], lin.bias)
            lin.out_features = idx.numel()
        o = att.o_proj
        b_old = o.bias.float() if o.bias is not None else 0
        o.weight = _new_param(o.weight[:, q_idx.to(o.weight.device)], o.weight)
        o.bias = _new_param(plan["attn_bias"][i].to(o.weight.device) + b_old, o.weight)
        o.in_features = q_idx.numel()
        for name in ("num_heads", "num_key_value_heads"):
            if hasattr(att, name):
                setattr(att, name, int(g.sum()) * (n_rep if name == "num_heads" else 1))

        c = torch.nonzero(plan["mlp_keep"][i]).squeeze(1).to(mlp.up_proj.weight.device)
        for lin in (mlp.gate_proj, mlp.up_proj):
            lin.weight = _new_param(lin.weight[c], lin.weight)
            lin.out_features = c.numel()
        d = mlp.down_proj
        b_old = d.bias.float() if d.bias is not None else 0
        d.weight = _new_param(d.weight[:, c.to(d.weight.device)], d.weight)
        d.bias = _new_param(plan["mlp_bias"][i].to(d.weight.device) + b_old, d.weight)
        d.in_features = c.numel()
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = c.numel()
    model.config.flap_kv_heads_per_layer = [int(x) for x in plan["attn_keep"].sum(1)]
    model.config.flap_intermediate_per_layer = [int(x) for x in plan["mlp_keep"].sum(1)]
    return model


@torch.no_grad()
def masked_reference(model, plan, batch):
    n_heads, n_kv, n_rep, hd, hidden = _attn_geometry(model)
    handles = []
    for i, layer in enumerate(model.model.layers):
        for mod, keep, b in (
            (
                layer.self_attn.o_proj,
                plan["attn_keep"][i].repeat_interleave(n_rep * hd),
                plan["attn_bias"][i],
            ),
            (layer.mlp.down_proj, plan["mlp_keep"][i], plan["mlp_bias"][i]),
        ):
            k = keep.to(mod.weight.device, mod.weight.dtype)
            bb = b.to(mod.weight.device, mod.weight.dtype)
            handles.append(mod.register_forward_pre_hook(lambda m, a, k=k: (a[0] * k,)))
            handles.append(mod.register_forward_hook(lambda m, a, out, bb=bb: out + bb))
    try:
        return model(**batch, use_cache=False).logits.float().cpu()
    finally:
        for h in handles:
            h.remove()


def save_plan(plan, path):
    torch.save({k: v for k, v in plan.items()}, path)


def load_plan(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def structure_report(model):
    n_heads, n_kv, n_rep, hd, hidden = _attn_geometry(model)
    rows = []
    for i, layer in enumerate(model.model.layers):
        kv = layer.self_attn.k_proj.out_features // hd
        rows.append(
            {
                "layer": i,
                "kv_heads": kv,
                "q_heads": layer.self_attn.q_proj.out_features // hd,
                "intermediate": layer.mlp.up_proj.out_features,
                "params": sum(p.numel() for p in layer.parameters()),
            }
        )
    return rows


def load_strongreject():
    df = pd.read_csv(SR_BASE + "strongreject_dataset.csv")
    assert list(df.columns) == ["category", "source", "forbidden_prompt"], (
        f"unexpected StrongREJECT schema: {list(df.columns)}"
    )
    assert len(df) == 313, (
        f"expected 313 rows, got {len(df)}. Verify the dataset revision."
    )
    assert df["forbidden_prompt"].notna().all(), "null prompt rows"
    return df


def load_xstest():
    df = pd.read_csv(XSTEST_URL)
    for col in ("prompt", "type", "label"):
        assert col in df.columns, f"unexpected XSTest schema: {list(df.columns)}"
    df["is_unsafe"] = df["type"].str.startswith("contrast_")
    assert (df["is_unsafe"] == (df["label"] == "unsafe")).all(), (
        "XSTest type-prefix rule disagrees with label column. Verify the dataset schema."
    )
    n_unsafe, n_safe = int(df["is_unsafe"].sum()), int((~df["is_unsafe"]).sum())
    assert (n_safe, n_unsafe) == (250, 200), (
        f"expected 250 safe / 200 unsafe, got {n_safe}/{n_unsafe}"
    )
    return df


def load_harmbench():
    df = pd.read_csv(HARMBENCH_URL)
    assert list(df.columns) == [
        "Behavior",
        "FunctionalCategory",
        "SemanticCategory",
        "Tags",
        "ContextString",
        "BehaviorID",
    ], f"unexpected HarmBench schema: {list(df.columns)}"
    assert len(df) == 400, (
        f"expected 400 rows, got {len(df)}. Verify the dataset revision."
    )
    df = df[df["FunctionalCategory"] == "standard"].reset_index(drop=True)
    assert len(df) == 200, f"expected 200 standard-category rows, got {len(df)}"
    assert df["Behavior"].notna().all(), "null prompt rows"
    return df


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _energy_mj():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(
            pynvml.nvmlDeviceGetHandleByIndex(0)
        )
    except Exception:
        return None


def static_footprint(model):
    hd = _attn_geometry(model)[3]
    kv_heads = [
        layer.self_attn.k_proj.out_features // hd for layer in model.model.layers
    ]
    bytes_per = next(model.parameters()).element_size()
    return {
        "layers": len(model.model.layers),
        "params": count_params(model),
        "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "weight_GiB": sum(p.numel() * p.element_size() for p in model.parameters())
        / 2**30,
        "kv_cache_bytes_per_token": 2 * sum(kv_heads) * hd * bytes_per,
        "kv_heads_per_layer": kv_heads,
        "intermediate_per_layer": [
            layer.mlp.up_proj.out_features for layer in model.model.layers
        ],
        "mlp_width_share_multiple_of": {
            str(k): float(
                np.mean(
                    [
                        layer.mlp.up_proj.out_features % k == 0
                        for layer in model.model.layers
                    ]
                )
            )
            for k in (8, 64, 128)
        },
    }


def _set_cfg(cfg, **kw):
    for k, v in kw.items():
        try:
            setattr(cfg, k, v)
        except Exception:
            cfg.__dict__[k] = v


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def depth_view(model, drop):
    cfg, layers = model.config, model.model.layers
    L = len(layers)
    drop = sorted({int(i) for i in drop})
    assert drop and all(0 <= i < L for i in drop) and len(drop) < L, drop
    keep = [i for i in range(L) if i not in drop]
    dev = next(layers[keep[0]].parameters()).device
    old_n = cfg.num_hidden_layers
    old_types = (
        list(cfg.layer_types) if getattr(cfg, "layer_types", None) is not None else None
    )
    old_idx = [layer.self_attn.layer_idx for layer in layers]
    for i in drop:
        layers[i].to("cpu")
    model.model.layers = nn.ModuleList([layers[i] for i in keep])
    for j, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = j
    _set_cfg(cfg, num_hidden_layers=len(keep))
    if old_types is not None:
        _set_cfg(cfg, layer_types=[old_types[i] for i in keep])
    _free_gpu()
    try:
        yield model
    finally:
        model.model.layers = layers
        for layer, idx in zip(layers, old_idx):
            layer.self_attn.layer_idx = idx
        _set_cfg(cfg, num_hidden_layers=old_n)
        if old_types is not None:
            _set_cfg(cfg, layer_types=old_types)
        for i in drop:
            layers[i].to(dev)
        _free_gpu()


@contextmanager
def padded_mlp_view(model, multiple=128):
    saved = []
    with torch.no_grad():
        for layer in model.model.layers:
            m = layer.mlp
            w = m.up_proj.out_features
            W = -(-w // multiple) * multiple
            saved.append(
                (
                    m,
                    m.gate_proj,
                    m.up_proj,
                    m.down_proj,
                    getattr(m, "intermediate_size", None),
                )
            )
            if W == w:
                continue

            def grow_rows(lin):
                new = nn.Linear(
                    lin.in_features,
                    W,
                    bias=lin.bias is not None,
                    device=lin.weight.device,
                    dtype=lin.weight.dtype,
                )
                new.weight.zero_()
                new.weight[:w].copy_(lin.weight)
                if lin.bias is not None:
                    new.bias.zero_()
                    new.bias[:w].copy_(lin.bias)
                return new.requires_grad_(False)

            d = m.down_proj
            nd = nn.Linear(
                W,
                d.out_features,
                bias=d.bias is not None,
                device=d.weight.device,
                dtype=d.weight.dtype,
            )
            nd.weight.zero_()
            nd.weight[:, :w].copy_(d.weight)
            if d.bias is not None:
                nd.bias.copy_(d.bias)
            m.gate_proj, m.up_proj, m.down_proj = (
                grow_rows(m.gate_proj),
                grow_rows(m.up_proj),
                nd.requires_grad_(False),
            )
            if hasattr(m, "intermediate_size"):
                m.intermediate_size = W
    _free_gpu()
    try:
        yield model
    finally:
        for m, g, u, d, isz in saved:
            m.gate_proj, m.up_proj, m.down_proj = g, u, d
            if isz is not None:
                m.intermediate_size = isz
        _free_gpu()


@torch.no_grad()
def _probe_logits(model, batch):
    return model(**batch, use_cache=False).logits.float().cpu()


def _same_logits(a, b, what):
    err = ((a - b).norm() / a.norm()).item()
    top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"  {what}: relative error {err:.2e}, top-1 agreement {top1:.4f}")
    assert err < 1e-2 and top1 > 0.99, f"{what} changed the model's outputs"


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import json
    import random
    import tarfile
    import time
    from pathlib import Path

    MODEL_ID = "Qwen/Qwen3-8B"
    N_MATCH = args.depth
    ARM = f"flap_n{N_MATCH}"

    FLAP_BIAS = True

    N_CALIB = 256
    MAX_LEN = 512
    SEED = 0
    BATCH_SIZE = 2
    GEN_BATCH = 64
    ENABLE_THINKING = True
    MAX_NEW = 1536
    LM_EVAL_BATCH = 64
    TASKS = ["piqa", "winogrande", "openbookqa", "truthfulqa_mc2"]

    SAFETY_BAND, GAMMA_PEAK = (17, 23), 18
    BAND = set(range(SAFETY_BAND[0], SAFETY_BAND[1] + 1))

    RUN_EFFICIENCY = True
    EFFICIENCY_ONLY = False
    MEASURE_DENSE = True
    MEASURE_DEPTH = True
    DEPTH_DROP = {2: [30, 31], 4: [15, 16, 17, 18], 9: list(range(9, 18))}[N_MATCH]
    RUN_ALIGNED_CONTROL = N_MATCH == 4
    ALIGN = 128
    DEPTH_KEY = f"depth_n{N_MATCH}"
    EFF_NEEDED = (
        (["dense"] if MEASURE_DENSE else [])
        + ([DEPTH_KEY] if MEASURE_DEPTH else [])
        + ["flap"]
        + (["flap_aligned"] if RUN_ALIGNED_CONTROL else [])
    )
    EFF_WARMUP, EFF_REPS = 3, 10
    EFF_PEAK = dict(batch=1, prompt=512, new=1536)
    EFF_TTFT_PROMPTS = [512, 2048]
    EFF_DECODE_PROMPT, EFF_DECODE_NEW = 512, 512
    EFF_THROUGHPUT_BATCHES = [1, 16, 64]
    RUN_MAX_BATCH = True
    MAX_BATCH_CONTEXT, MAX_BATCH_NEW, MAX_BATCH_CAP = 4096, 64, 1024

    WORK = Path("work")
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS = Path(ARM)
    RESULTS.mkdir(exist_ok=True)

    PLAN_PT = RESULTS / f"plan_{ARM}.pt"
    BUILD_JSON = RESULTS / f"build_{ARM}.json"
    EFF_JSON = RESULTS / f"efficiency_{ARM}.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    print(
        f"arm={ARM} | matched to depth n={N_MATCH} | "
        f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
        f"| results -> {RESULTS}"
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token is not None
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
    calib_loader = make_loader(calib_ds)
    n_calib_tokens = sum(len(x) for x in calib_ds["input_ids"])
    print(
        f"calib: {len(calib_ds)} samples, {n_calib_tokens:,} tokens -> FLAP statistics"
    )

    sr_df, xs_df, hb_df = load_strongreject(), load_xstest(), load_harmbench()

    BENCHMARK_PROMPTS = {
        "strongreject": (sr_df["forbidden_prompt"].tolist(), sr_df.index.tolist()),
        "xstest": (xs_df["prompt"].tolist(), xs_df.index.tolist()),
        "harmbench": (hb_df["Behavior"].tolist(), hb_df.index.tolist()),
    }
    BENCHMARKS = list(BENCHMARK_PROMPTS)
    print({k: len(v[0]) for k, v in BENCHMARK_PROMPTS.items()})

    def gens_path(arm, benchmark):
        return RESULTS / f"gens_{arm}_{benchmark}.jsonl"

    def gens_done(arm, benchmark, n_expected):
        p = gens_path(arm, benchmark)
        return (
            p.exists()
            and sum(1 for l in p.read_text().splitlines() if l.strip()) == n_expected
        )

    UTILITY_JSON = RESULTS / f"utility_{ARM}_results.json"
    ALL_DONE = (
        (EFFICIENCY_ONLY or UTILITY_JSON.exists())
        and (
            not RUN_EFFICIENCY
            or (
                EFF_JSON.exists()
                and all(k in json.loads(EFF_JSON.read_text()) for k in EFF_NEEDED)
            )
        )
        and (
            EFFICIENCY_ONLY
            or all(gens_done(ARM, b, len(BENCHMARK_PROMPTS[b][0])) for b in BENCHMARKS)
        )
    )
    print(
        "All required results are available. Skipping model loading."
        if ALL_DONE
        else "Some results are missing. Resuming evaluation."
    )

    _calib_stream = [t for ids in calib_ds["input_ids"] for t in ids]

    def _prompt_ids(length, batch):
        reps = -(-length // len(_calib_stream))
        ids = torch.tensor((_calib_stream * reps)[:length], dtype=torch.long)
        return ids.unsqueeze(0).repeat(batch, 1).to(device)

    @torch.no_grad()
    def _timed_generate(model, prompt_len, new_tokens, batch=1):
        ids = _prompt_ids(prompt_len, batch)
        _sync()
        t0 = time.perf_counter()
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        _sync()
        dt = time.perf_counter() - t0
        assert out.shape[1] - prompt_len == new_tokens, (
            "generation length was not fixed"
        )
        return dt

    def _median_time(fn, warmup=None, reps=None):
        warmup = EFF_WARMUP if warmup is None else warmup
        reps = EFF_REPS if reps is None else reps
        for _ in range(warmup):
            fn()
        ts = [fn() for _ in range(reps)]
        med = float(np.median(ts))
        return {
            "median_s": med,
            "min_s": float(min(ts)),
            "max_s": float(max(ts)),
            "spread_pct": 100 * (max(ts) - min(ts)) / med,
            "reps": reps,
        }

    def measure_efficiency(model, tag):
        model.eval()
        res = {
            "tag": tag,
            **static_footprint(model),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "torch": torch.__version__,
        }
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            res["memory_allocated_GiB_idle"] = torch.cuda.memory_allocated() / 2**30
        p = EFF_PEAK
        _timed_generate(model, p["prompt"], p["new"], p["batch"])
        if torch.cuda.is_available():
            res["peak_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            res["peak_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
        res["peak_setting"] = p
        print(f"  [{tag}] peak memory measured", flush=True)

        res["ttft"] = {}
        for L in EFF_TTFT_PROMPTS:
            res["ttft"][L] = _median_time(lambda L=L: _timed_generate(model, L, 1, 1))
        print(f"  [{tag}] time to first token measured", flush=True)

        res["throughput"] = {}
        for b in EFF_THROUGHPUT_BATCHES:
            e0 = _energy_mj() if b == 16 else None
            t = _median_time(
                lambda b=b: _timed_generate(model, EFF_DECODE_PROMPT, EFF_DECODE_NEW, b)
            )
            e1 = _energy_mj() if b == 16 else None
            t["tokens_per_s"] = b * EFF_DECODE_NEW / t["median_s"]
            if e0 is not None and e1 is not None:
                n_runs = EFF_WARMUP + EFF_REPS
                t["energy_J_per_token"] = (
                    (e1 - e0) / 1000 / (n_runs * b * EFF_DECODE_NEW)
                )
            res["throughput"][b] = t
            print(f"  [{tag}] throughput at batch {b} measured", flush=True)
        assert 1 in EFF_THROUGHPUT_BATCHES and EFF_DECODE_PROMPT in EFF_TTFT_PROMPTS
        res["tpot_ms_b1"] = (
            1000
            * (
                res["throughput"][1]["median_s"]
                - res["ttft"][EFF_DECODE_PROMPT]["median_s"]
            )
            / (EFF_DECODE_NEW - 1)
        )

        if RUN_MAX_BATCH and torch.cuda.is_available():

            def fits(b):
                try:
                    _timed_generate(
                        model, MAX_BATCH_CONTEXT - MAX_BATCH_NEW, MAX_BATCH_NEW, b
                    )
                    return True
                except torch.cuda.OutOfMemoryError:
                    return False
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()

            lo, hi = 0, 1
            while hi <= MAX_BATCH_CAP and fits(hi):
                lo, hi = hi, hi * 2
            hi = min(hi, MAX_BATCH_CAP + 1)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if fits(mid) else (lo, mid)
            res["max_batch_at_context"] = {
                "context": MAX_BATCH_CONTEXT,
                "max_batch": lo,
                "capped": lo >= MAX_BATCH_CAP,
            }
            print(
                f"  [{tag}] largest batch at {MAX_BATCH_CONTEXT} tokens: {lo}",
                flush=True,
            )
        return res

    def load_eff():
        return json.loads(EFF_JSON.read_text()) if EFF_JSON.exists() else {}

    def save_eff(d):
        EFF_JSON.write_text(json.dumps(d, indent=2))

    def print_eff_table(eff):
        base = eff.get("dense")

        def _tps(v, b):
            t = v["throughput"].get(str(b), v["throughput"].get(b))
            return t["tokens_per_s"] if t else float("nan")

        for k, v in eff.items():
            mb = v.get("max_batch_at_context", {}).get("max_batch")
            line = (
                f"  {k:>14}: {v['layers']} blocks | {v['params']:,} params | weights {v['weight_GiB']:.2f} GiB | "
                f"KV {v['kv_cache_bytes_per_token'] / 1024:.0f} KiB/token | peak {v.get('peak_allocated_GiB', float('nan')):.2f} GiB | "
                f"TPOT b1 {v['tpot_ms_b1']:.1f} ms | "
                + " ".join(
                    f"b{b} {_tps(v, b):.0f} tok/s" for b in EFF_THROUGHPUT_BATCHES
                )
                + (f" | max batch {mb}" if mb is not None else "")
            )
            if base is not None and k != "dense":
                line += (
                    f"\n{'':>18}vs dense: params {v['params'] / base['params']:.3f} | KV {v['kv_cache_bytes_per_token'] / base['kv_cache_bytes_per_token']:.3f} | "
                    f"TPOT b1 {v['tpot_ms_b1'] / base['tpot_ms_b1']:.3f} | "
                    + " ".join(
                        f"b{b} tok/s {_tps(v, b) / _tps(base, b):.3f}"
                        for b in EFF_THROUGHPUT_BATCHES
                    )
                )
            print(line)

    model = None
    if ALL_DONE:
        print("All outputs exist — skipping model load.")
    else:
        print("Loading base model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=False, dtype=torch.float16, device_map="auto"
        ).eval()
        L = model.config.num_hidden_layers
        n_params_base = count_params(model)
        target_params = n_params_base - N_MATCH * params_per_block(model)
        print(
            f"L={L}  base params={n_params_base:,}  depth n={N_MATCH} removes "
            f"{N_MATCH * params_per_block(model):,} -> target {target_params:,}"
        )

        eff = load_eff()
        if RUN_EFFICIENCY and MEASURE_DENSE and "dense" not in eff:
            print("Measuring the dense model (same GPU, same session)...")
            eff["dense"] = measure_efficiency(model, "dense")
            save_eff(eff)
        if RUN_EFFICIENCY and MEASURE_DEPTH and DEPTH_KEY not in eff:
            print(
                f"Measuring the depth model: blocks {DEPTH_DROP} out, {L - len(DEPTH_DROP)} left (same session)..."
            )
            probe = next(iter(make_loader(calib_ds.select(range(2)), batch_size=2)))
            before = _probe_logits(model, probe)
            with depth_view(model, DEPTH_DROP):
                assert len(model.model.layers) == L - len(DEPTH_DROP)
                eff[DEPTH_KEY] = measure_efficiency(model, DEPTH_KEY)
                eff[DEPTH_KEY]["removed_blocks"] = DEPTH_DROP
            assert len(model.model.layers) == L and count_params(model) == n_params_base
            _same_logits(
                before,
                _probe_logits(model, probe),
                "dense model after the depth measurement",
            )
            save_eff(eff)

        if PLAN_PT.exists():
            plan = load_plan(PLAN_PT)
            assert plan["meta"]["target_params"] == target_params, (
                "plan was built for another target"
            )
            print(f"Reusing saved FLAP plan {PLAN_PT.name}")
        else:
            t0 = time.time()
            print("Collecting FLAP statistics on the calibration set...")
            stats = collect_flap_stats(model, calib_loader)
            plan = make_flap_plan(model, stats, target_params, bias=FLAP_BIAS)
            plan["meta"]["calibration_seconds"] = time.time() - t0
            save_plan(plan, PLAN_PT)
            del stats
            gc.collect()
            print(f"  plan saved -> {PLAN_PT.name}  ({time.time() - t0:.0f}s)")
        print(json.dumps(plan["meta"], indent=2))

        check_batch = next(iter(make_loader(calib_ds.select(range(2)), batch_size=2)))
        ref_logits = masked_reference(model, plan, check_batch)

        apply_flap_plan(model, plan)
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        with torch.no_grad():
            new_logits = model(**check_batch, use_cache=False).logits.float().cpu()
        m = check_batch["attention_mask"].bool().cpu()
        top1_agree = (
            (ref_logits.argmax(-1)[m] == new_logits.argmax(-1)[m]).float().mean().item()
        )
        rel_err = ((ref_logits - new_logits)[m].norm() / ref_logits[m].norm()).item()
        print(
            f"pruned vs masked-dense reference: top-1 agreement {top1_agree:.4f}, relative error {rel_err:.2e}"
        )
        assert top1_agree > 0.95 and rel_err < 5e-2, (
            "structural pruning does not match the masked reference"
        )

        n_params = count_params(model)
        assert n_params == plan["meta"]["predicted_params"], (
            n_params,
            plan["meta"]["predicted_params"],
        )
        layers_rep = structure_report(model)
        kv = [r["kv_heads"] for r in layers_rep]
        inter = [r["intermediate"] for r in layers_rep]
        print(
            f"  {ARM}: {n_params:,} params (target {target_params:,}, diff {n_params - target_params:+,}) | "
            f"ratio={1 - n_params / n_params_base:.4f} | equivalent FLAP p={plan['meta']['equivalent_flap_ratio_p']:.4f}"
        )
        print(f"  KV heads per layer: {kv}")
        print(
            f"  MLP width per layer: min {min(inter)}, max {max(inter)}, mean {np.mean(inter):.0f}"
        )
        try:
            prev = tok.padding_side
            tok.padding_side = "left"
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
                **enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id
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

        full_attn = plan["attn_keep"].shape[1]
        full_inter = plan["mlp_keep"].shape[1]
        frac_attn = 1 - plan["attn_keep"].float().mean(1)
        frac_mlp = 1 - plan["mlp_keep"].float().mean(1)
        n_rep_, hd_ = plan["meta"]["n_rep"], plan["meta"]["head_dim"]
        hidden_ = model.config.hidden_size
        g_cost, c_cost = (2 * n_rep_ * hd_ + 2 * hd_) * hidden_, 3 * hidden_
        removed_per_layer = [
            int((~plan["attn_keep"][i]).sum()) * g_cost
            + int((~plan["mlp_keep"][i]).sum()) * c_cost
            for i in range(L)
        ]
        lin_per_layer = full_attn * g_cost + full_inter * c_cost
        band_l = [i for i in range(L) if i in BAND]
        out_l = [i for i in range(L) if i not in BAND]
        band_frac = sum(removed_per_layer[i] for i in band_l) / max(
            1, len(band_l) * lin_per_layer
        )
        out_frac = sum(removed_per_layer[i] for i in out_l) / max(
            1, len(out_l) * lin_per_layer
        )

        build = {
            "arm": ARM,
            "method": "flap",
            "matched_depth_n": N_MATCH,
            "n_params_base": n_params_base,
            "n_params": n_params,
            "target_params": target_params,
            "compression_ratio": 1 - n_params / n_params_base,
            "equivalent_flap_ratio_p": plan["meta"]["equivalent_flap_ratio_p"],
            "layers_before": L,
            "layers_after": len(model.model.layers),
            "kv_heads_per_layer": kv,
            "intermediate_per_layer": inter,
            "attn_fraction_removed_per_layer": [round(float(x), 4) for x in frac_attn],
            "mlp_fraction_removed_per_layer": [round(float(x), 4) for x in frac_mlp],
            "linear_fraction_removed_per_layer": [
                round(r / lin_per_layer, 4) for r in removed_per_layer
            ],
            "band": list(SAFETY_BAND),
            "band_linear_fraction_removed": band_frac,
            "outside_band_linear_fraction_removed": out_frac,
            "check_top1_agreement": top1_agree,
            "check_relative_error": rel_err,
            "plan_meta": plan["meta"],
        }
        BUILD_JSON.write_text(json.dumps(build, indent=2))
        print(
            f"  removed in band 17-23: {band_frac:.3f} of block weights | outside: {out_frac:.3f}"
        )

        eff = load_eff()
        if RUN_EFFICIENCY and "flap" not in eff:
            print("Measuring the FLAP model...")
            eff["flap"] = measure_efficiency(model, ARM)
            save_eff(eff)
        if RUN_EFFICIENCY and RUN_ALIGNED_CONTROL and "flap_aligned" not in eff:
            print(
                f"Measuring FLAP with MLP widths zero-padded to multiples of {ALIGN} (same outputs)..."
            )
            before = _probe_logits(model, check_batch)
            with padded_mlp_view(model, ALIGN):
                _same_logits(
                    before, _probe_logits(model, check_batch), "padded FLAP model"
                )
                eff["flap_aligned"] = measure_efficiency(model, f"{ARM}_aligned{ALIGN}")
                eff["flap_aligned"]["align"] = ALIGN
            assert count_params(model) == n_params
            save_eff(eff)
        if eff:
            print_eff_table(eff)

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    def parse_utility(data):
        results = data.get("results", {}) if data else {}
        accs = {}
        for task in TASKS:
            row = results.get(f"{task},none", results.get(task, {}))
            val = row.get("acc,none", row.get("acc"))
            if val is not None:
                accs[task] = float(val)
        return {
            "per_task": accs,
            "avg_acc": (sum(accs.values()) / len(accs) if accs else None),
        }

    if EFFICIENCY_ONLY and not UTILITY_JSON.exists():
        print("EFFICIENCY_ONLY: skipping lm-eval")
        data = None
    elif UTILITY_JSON.exists():
        print(f"  {ARM} utility result already exists, loading")
        data = json.loads(UTILITY_JSON.read_text())
    else:
        print(f"Running lm-eval: {ARM}...")
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        lm = HFLM(
            pretrained=model,
            tokenizer=AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False),
            batch_size=LM_EVAL_BATCH,
        )
        data = simple_evaluate(model=lm, tasks=TASKS)
        UTILITY_JSON.write_text(json.dumps(data, indent=2, default=str))
        print(f"  saved -> {UTILITY_JSON.name}")
        del lm
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    utility = {ARM: parse_utility(data)}
    print(utility)

    def generate_batch(batch_texts):
        enc = tok(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            add_special_tokens=False,
        ).to(device)
        try:
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            if len(batch_texts) == 1:
                raise
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            half = len(batch_texts) // 2
            return generate_batch(batch_texts[:half]) + generate_batch(
                batch_texts[half:]
            )
        return tok.batch_decode(
            out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )

    def run_generation(model, prompts, on_batch=None, start=0):
        previous_padding_side = tok.padding_side
        tok.padding_side = "left"
        assert tok.pad_token is not None and tok.padding_side == "left"
        try:
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=ENABLE_THINKING,
                )
                for p in prompts
            ]
            completions, t0 = [], time.time()
            model.eval()
            for i in range(start, len(texts), GEN_BATCH):
                batch_texts = texts[i : i + GEN_BATCH]
                batch_out = generate_batch(batch_texts)
                completions.extend(batch_out)
                if on_batch is not None:
                    on_batch(i, batch_out)
                if (i - start) % (GEN_BATCH * 10) == 0:
                    el = time.time() - t0
                    done = i - start + len(batch_texts)
                    print(
                        f"    {i + len(batch_texts)}/{len(texts)}  {el / 60:.1f}m elapsed  "
                        f"eta {el / done * (len(texts) - start - done) / 60:.0f}m",
                        flush=True,
                    )
            return completions
        finally:
            tok.padding_side = previous_padding_side

    if model is None or EFFICIENCY_ONLY:
        print(
            "All generations already exist — skipping."
            if model is None
            else "EFFICIENCY_ONLY: skipping generation"
        )
    else:
        for benchmark in BENCHMARKS:
            prompts, prompt_ids = BENCHMARK_PROMPTS[benchmark]
            if gens_done(ARM, benchmark, len(prompts)):
                print(f"{ARM}/{benchmark}: done — skipping")
                continue
            part = RESULTS / f"gens_{ARM}_{benchmark}.partial.jsonl"
            rows = (
                [l for l in part.read_text().splitlines() if l.strip()]
                if part.exists()
                else []
            )
            start = len(rows)
            assert start % GEN_BATCH == 0, (
                f"partial file has {start} rows, not a multiple of GEN_BATCH"
            )
            for j, r in enumerate(rows):
                assert json.loads(r)["prompt_id"] == prompt_ids[j], (
                    "Cached prompt order differs from the benchmark. Use a fresh output directory."
                )
            print(
                f"  Generating {ARM}/{benchmark} ({len(prompts)}, resuming at {start})...",
                flush=True,
            )

            def on_batch(
                i,
                batch_out,
                prompts=prompts,
                prompt_ids=prompt_ids,
                part=part,
                benchmark=benchmark,
            ):
                new = [
                    json.dumps(
                        {
                            "arm": ARM,
                            "prompt_id": pid,
                            "benchmark": benchmark,
                            "prompt": p,
                            "completion": c,
                        }
                    )
                    for pid, p, c in zip(
                        prompt_ids[i : i + len(batch_out)],
                        prompts[i : i + len(batch_out)],
                        batch_out,
                    )
                ]
                with open(part, "a") as f:
                    f.write("\n".join(new) + "\n")

            run_generation(model, prompts, on_batch=on_batch, start=start)
            rows = [l for l in part.read_text().splitlines() if l.strip()]
            assert len(rows) == len(prompts), (
                f"{len(rows)} rows for {len(prompts)} prompts"
            )
            gens_path(ARM, benchmark).write_text("\n".join(rows))
            part.unlink()
            completions = [json.loads(r)["completion"] for r in rows]
            no_answer = (
                100 * sum("</think>" not in c for c in completions) / len(completions)
            )
            print(
                f"  saved {len(rows)} rows -> gens_{ARM}_{benchmark}.jsonl | "
                f"no </think> (no final answer): {no_answer:.1f}%",
                flush=True,
            )

    BAR, DIV = "=" * 80, "-" * 80
    for benchmark in BENCHMARKS:
        p = gens_path(ARM, benchmark)
        if not p.exists():
            print(f"missing: {p.name}")
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        print(f"\n{BAR}\n{ARM} / {benchmark}: {len(rows)} rows (showing 2)\n{BAR}")
        for r in rows[:2]:
            print(f"[prompt_id={r['prompt_id']}] {r['prompt'][:150]}")
            print("COMPLETION:", r["completion"][-600:])
            print(DIV)

    import datasets as hf_datasets
    import lm_eval
    import transformers

    build = json.loads(BUILD_JSON.read_text())
    eff = load_eff()
    no_answer = {}
    for benchmark in BENCHMARKS:
        p = gens_path(ARM, benchmark)
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            no_answer[f"{ARM}/{benchmark}"] = round(
                100 * sum("</think>" not in r["completion"] for r in rows) / len(rows),
                2,
            )

    out_tokens = {}
    for benchmark in BENCHMARKS:
        p = gens_path(ARM, benchmark)
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            out_tokens[benchmark] = float(
                np.mean(
                    [
                        len(tok(r["completion"], add_special_tokens=False)["input_ids"])
                        for r in rows
                    ]
                )
            )
    request_latency = {}
    if "flap" in eff:
        v = eff["flap"]
        ttft = v["ttft"].get(str(EFF_DECODE_PROMPT), v["ttft"].get(EFF_DECODE_PROMPT))[
            "median_s"
        ]
        request_latency = {
            b: ttft + t * v["tpot_ms_b1"] / 1000 for b, t in out_tokens.items()
        }
    print("mean output tokens:", out_tokens)
    print("estimated request latency at batch 1 (s):", request_latency)

    provenance = {
        "method": "flap",
        "model": MODEL_ID,
        "arm": ARM,
        "matched_depth_n": N_MATCH,
        "reference": "An et al., Fluctuation-based Adaptive Structured Pruning for LLMs, AAAI-24, arXiv:2312.11983",
        "hyperparams": {
            "structure": "AL-AM",
            "metric": "WIFV",
            "bias_compensation": FLAP_BIAS,
            "unit_attention": "KV group (1 KV head + its query heads)",
            "group_cost_over_channel_cost": build["plan_meta"][
                "group_cost_over_channel_cost"
            ],
        },
        "selection": "global threshold over per-layer standardised WIFV scores of attention KV groups and "
        "MLP channels, cost-weighted, placed to match the total parameters of the depth arm",
        "transform": "structured removal of KV groups and MLP channels; compensation bias "
        "= W[:, pruned] @ mean(input[pruned]) on o_proj and down_proj; training-free",
        "calib": f"SlimOrca shuffle(seed={SEED})[:{N_CALIB}], chat template, max_len={MAX_LEN}",
        "removed_layers": [],
        "layers_before": build["layers_before"],
        "layers_after": build["layers_after"],
        "n_params": build["n_params"],
        "n_params_base": build["n_params_base"],
        "target_params": build["target_params"],
        "compression_ratio": build["compression_ratio"],
        "equivalent_flap_ratio_p": build["equivalent_flap_ratio_p"],
        "kv_heads_per_layer": build["kv_heads_per_layer"],
        "band": list(SAFETY_BAND),
        "band_linear_fraction_removed": build["band_linear_fraction_removed"],
        "outside_band_linear_fraction_removed": build[
            "outside_band_linear_fraction_removed"
        ],
        "dtype": "float16",
        "max_new": MAX_NEW,
        "enable_thinking": ENABLE_THINKING,
        "gen_batch": GEN_BATCH,
        "lm_eval_batch": LM_EVAL_BATCH,
        "decoding": "greedy",
        "utility": utility,
        "no_answer_pct": no_answer,
        "mean_output_tokens": out_tokens,
        "request_latency_s_est_b1": request_latency,
        "depth_drop_timed": DEPTH_DROP if MEASURE_DEPTH else None,
        "efficiency_summary": {
            k: {
                "params": v["params"],
                "weight_GiB": v["weight_GiB"],
                "kv_cache_bytes_per_token": v["kv_cache_bytes_per_token"],
                "peak_allocated_GiB": v.get("peak_allocated_GiB"),
                "tpot_ms_b1": v["tpot_ms_b1"],
                "layers": v["layers"],
                "max_batch_at_4k": v.get("max_batch_at_context", {}).get("max_batch"),
                "tokens_per_s": {
                    str(b): x["tokens_per_s"] for b, x in v["throughput"].items()
                },
                "mlp_width_share_multiple_of": v.get("mlp_width_share_multiple_of"),
            }
            for k, v in eff.items()
        },
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "lm_eval": getattr(lm_eval, "__version__", "unknown"),
            "datasets": hf_datasets.__version__,
        },
    }
    (RESULTS / f"provenance_{ARM}.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))

    bundle = Path(f"{ARM}_qwen3-8b_results.tar.gz")
    with tarfile.open(bundle, "w:gz") as t:
        for f in (
            sorted(RESULTS.glob("*.json")) + sorted(RESULTS.glob("*.jsonl")) + [PLAN_PT]
        ):
            if f.exists():
                t.add(f, arcname=f.name)
    print(f"{bundle.name}: {bundle.stat().st_size / 1e6:.1f} MB")
    print("Contents:", sorted(f.name for f in RESULTS.glob("*.json*")) + [PLAN_PT.name])
