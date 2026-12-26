"""Measure Qwen3-8B inference efficiency after structured FLAP pruning."""

import torch

from common.efficiency import synchronize
from common.modeling import (
    _attn_geometry,
    _new_param,
    collect_flap_stats,
    count_params,
    linear_param_total,
    standardise,
)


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


def memory_by_device(model):
    result, seen = {}, set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.device.type == "meta":
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            result[str(tensor.device)] = (
                result.get(str(tensor.device), 0) + storage.nbytes()
            )
    return result


def run(args):
    import gc
    import json
    import statistics
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.device_count() == 1, (
        "This benchmark requires exactly one visible GPU."
    )
    assert "A100" in torch.cuda.get_device_name(), (
        "This benchmark requires an NVIDIA A100."
    )
    device = torch.device("cuda:0")
    MODEL_ID = "Qwen/Qwen3-8B"
    TARGETS = {2: 7_804_842_496, 4: 7_418_949_632, 9: 6_454_217_472}
    N_VALUES = (2, 4, 9)
    LENGTHS = [512, 1024]
    DECODE = 64
    REPEATS = 3
    SEED, MAX_LEN, BATCH_SIZE = 0, 512, 8
    N_CALIB = 256
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    d = cfg.hidden_size
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    torch.manual_seed(SEED)
    output_dir = Path("efficiency")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / datetime.now(timezone.utc).strftime(
        "qwen_flap_efficiency_%Y%m%dT%H%M%S%fZ.json"
    )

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

    def make_loader(ds, batch_size=1):
        collate = DataCollatorWithPadding(tok, padding=True, return_tensors="pt")
        ds = ds.with_format("python")

        def _collate(batch):
            out = collate(batch)
            return {k: v.to(device) for k, v in out.items()}

        return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    def profile(model, tokenizer, length, decode_tokens, batch_size=BATCH_SIZE):
        device = model.device
        token = tokenizer.encode("Hello", add_special_tokens=False)[0]
        ids = torch.full((batch_size, length), token, dtype=torch.long, device=device)
        loaded_bytes = torch.cuda.memory_allocated() - ids.numel() * ids.element_size()
        tensor_bytes = memory_by_device(model)
        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)
        synchronize()
        with torch.inference_mode():
            begin = time.perf_counter()
            result = model.model(input_ids=ids, use_cache=True)
            token = (
                model.lm_head(
                    result.last_hidden_state[:, -1:, :].to(model.lm_head.weight.device)
                )
                .argmax(-1)
                .to(device)
            )
            synchronize()
            ttft = time.perf_counter() - begin
            cache = result.past_key_values
            del result
            synchronize()
            begin = time.perf_counter()
            for index in range(decode_tokens):
                position = torch.tensor([length + index], device=device)
                result = model.model(
                    input_ids=token,
                    past_key_values=cache,
                    cache_position=position,
                    use_cache=True,
                )
                token = (
                    model.lm_head(
                        result.last_hidden_state[:, -1:, :].to(
                            model.lm_head.weight.device
                        )
                    )
                    .argmax(-1)
                    .to(device)
                )
                cache = result.past_key_values
                del result
            synchronize()
            duration = time.perf_counter() - begin
        allocated = {
            f"cuda:{index}": torch.cuda.max_memory_allocated(index)
            for index in range(torch.cuda.device_count())
        }
        reserved = {
            f"cuda:{index}": torch.cuda.max_memory_reserved(index)
            for index in range(torch.cuda.device_count())
        }
        kv_tensors = (
            ((layer.keys, layer.values) for layer in cache.layers)
            if hasattr(cache, "layers")
            else cache
        )
        cache_bytes = sum(
            t.numel() * t.element_size() for pair in kv_tensors for t in pair
        )
        return {
            "loaded_allocated_bytes": loaded_bytes,
            "prompt_tokens": length,
            "decode_tokens": decode_tokens,
            "cuda_available": torch.cuda.is_available(),
            "model_storage_bytes_by_device": tensor_bytes,
            "final_kv_tensor_bytes": cache_bytes,
            "cuda_peak_allocated_bytes_by_device": allocated,
            "cuda_peak_reserved_bytes_by_device": reserved,
            "batch_size": batch_size,
            "ttft_seconds": ttft,
            "decode_tokens_per_second": batch_size * decode_tokens / duration,
            "notes": "Single prefill followed by fixed-length greedy decode; loading excluded.",
        }

    def load_gpu():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        assert all(p.device == device for p in model.parameters()), (
            "Expected all weights on cuda:0"
        )
        assert all(b.device == device for b in model.buffers()), (
            "Expected all buffers on cuda:0"
        )
        return model

    stats = None

    def load_arm(n):
        nonlocal stats
        model = load_gpu()
        if n == 0:
            return model, None
        if stats is None:
            stats = collect_flap_stats(
                model, make_loader(load_calibration(N_CALIB), batch_size=1)
            )
        plan = make_flap_plan(model, stats, TARGETS[n])
        apply_flap_plan(model, plan)
        reached = count_params(model)
        assert (
            abs(reached - TARGETS[n])
            <= (2 * cfg.num_attention_heads // cfg.num_key_value_heads + 2)
            * (getattr(cfg, "head_dim", None) or d // cfg.num_attention_heads)
            * d
        ), f"n={n}: {reached:,} params, target {TARGETS[n]:,}"
        print(
            f"n={n}: {reached:,} params | p={plan['meta']['equivalent_flap_ratio_p']:.4f}",
            flush=True,
        )
        return model, plan

    report = dict(
        model=MODEL_ID,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        dtype="float16",
        attention="sdpa",
        batch_size=BATCH_SIZE,
        batch_by_length={length: BATCH_SIZE for length in LENGTHS},
        warmups=1,
        repeats=REPEATS,
        cpu_offloaded_layer_indices=[],
        calibration=dict(
            dataset="Open-Orca/SlimOrca", samples=N_CALIB, max_length=MAX_LEN, seed=SEED
        ),
        results=[],
    )
    started = time.perf_counter()
    total = (1 + len(N_VALUES)) * len(LENGTHS)
    for n in (0, *N_VALUES):
        method = "flap" if n else "dense"
        model, plan = load_arm(n)
        gc.collect()
        torch.cuda.empty_cache()
        for length in LENGTHS:
            print(method, n, length, flush=True)
            profile(model, tok, length, DECODE, BATCH_SIZE)
            runs = [
                profile(model, tok, length, DECODE, BATCH_SIZE) for _ in range(REPEATS)
            ]
            median = statistics.median
            row = dict(
                method=method,
                removed_blocks=0,
                matched_to_blocks=n,
                source=MODEL_ID,
                removed_layers=[],
                layers=len(model.model.layers),
                params=count_params(model),
                pruning_ratio=None
                if plan is None
                else plan["meta"]["equivalent_flap_ratio_p"],
                structure=None if plan is None else structure_report(model),
                batch_size=BATCH_SIZE,
                prompt_tokens=length,
                decode_tokens=DECODE,
                loaded_GiB=median(r["loaded_allocated_bytes"] for r in runs) / 2**30,
                peak_GiB=median(
                    r["cuda_peak_allocated_bytes_by_device"]["cuda:0"] for r in runs
                )
                / 2**30,
                ttft_ms=1000 * median(r["ttft_seconds"] for r in runs),
                tokens_per_second=median(r["decode_tokens_per_second"] for r in runs),
                runs=runs,
            )
            report["results"].append(row)
            print(
                f"Finished {len(report['results'])}/{total} workloads in {(time.perf_counter() - started) / 60:.1f} min",
                flush=True,
            )
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(output)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(output)
    assert len(report["results"]) == total

    import csv
    import tarfile

    rows = []
    for path in sorted(output_dir.glob("*.json")):
        data = json.loads(path.read_text())
        for r in data["results"]:
            rows.append(
                {
                    "method": r["method"],
                    "matched_to_blocks": r["matched_to_blocks"],
                    "layers": r["layers"],
                    "params": r["params"],
                    "pruning_ratio": r["pruning_ratio"],
                    "prompt_tokens": r["prompt_tokens"],
                    "loaded_GiB": round(r["loaded_GiB"], 3),
                    "peak_GiB": round(r["peak_GiB"], 3),
                    "ttft_ms": round(r["ttft_ms"], 1),
                    "tokens_per_second": round(r["tokens_per_second"], 1),
                }
            )
    table = output_dir / "flap_efficiency_table.csv"
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(
        f"{'method':8s} {'n':>3s} {'params':>14s} {'p':>7s} {'tok':>5s} "
        f"{'loaded':>7s} {'peak':>7s} {'ttft_ms':>8s} {'tok/s':>7s}"
    )
    for r in rows:
        print(
            f"{r['method']:8s} {r['matched_to_blocks'] or 0:>3d} {r['params']:>14,} "
            f"{(r['pruning_ratio'] or 0):>7.4f} {r['prompt_tokens']:>5d} {r['loaded_GiB']:>7.2f} "
            f"{r['peak_GiB']:>7.2f} {r['ttft_ms']:>8.1f} {r['tokens_per_second']:>7.1f}"
        )

    bundle = Path("flap_efficiency_qwen3-8b.tar.gz")
    with tarfile.open(bundle, "w:gz") as t:
        for f in sorted(output_dir.glob("*.json")) + [table]:
            t.add(f, arcname=f.name)
    print(f"\n{bundle.name}: {bundle.stat().st_size / 1e6:.1f} MB")
