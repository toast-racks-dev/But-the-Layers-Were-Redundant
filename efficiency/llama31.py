"""Benchmark dense and depth-pruned Llama 3.1 models on a single A100."""

import torch

from common.efficiency import memory_by_device, synchronize
from common.modeling import delete_layers, fuse_lt, last_positions, lorp_select


@torch.no_grad()
def residual_states(model, enc, boundaries=None, last_only=False):
    # Retain only the requested residual boundaries to limit activation memory.
    count = len(model.model.layers) + 1
    selected = set(range(count) if boundaries is None else boundaries)
    if not selected or not selected.issubset(range(count)):
        raise ValueError("Invalid residual boundaries")
    states = [None] * count
    last = last_positions(enc["attention_mask"]) if last_only else None

    def save(index, value):
        if last_only:
            rows = torch.arange(value.shape[0], device=value.device)
            value = value[rows, last.to(value.device)].float().cpu()
        states[index] = value

    handles = []
    if 0 in selected:
        handles.append(
            model.model.layers[0].register_forward_pre_hook(
                lambda m, args: save(0, args[0])
            )
        )
    for index, block in enumerate(model.model.layers):
        if index + 1 not in selected:
            continue

        def capture(module, args, output, index=index):
            save(index + 1, output[0] if isinstance(output, tuple) else output)

        handles.append(block.register_forward_hook(capture))
    try:
        model.model(**enc, use_cache=False)
        if any(states[index] is None for index in selected):
            raise RuntimeError("Missing raw residual boundary")
        return tuple(states)
    finally:
        for handle in handles:
            handle.remove()


def angular(a, b):
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return torch.acos((a * b).sum(-1).clamp(-1, 1)) / torch.pi


@torch.no_grad()
def test_fusion(model, i_star, T, batch):
    cache = {}
    h = model.model.layers[i_star].mlp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    model.model(**batch, use_cache=False)
    M_old = cache["M"]
    h.remove()

    fuse_lt(model, i_star, T)

    cache.clear()
    h = model.model.layers[i_star].mlp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    model.model(**batch, use_cache=False)
    M_new = cache["M"]
    h.remove()

    expected = M_old.float() @ T.to(M_old.device).float()
    abs_err = (M_new.float() - expected).abs().max().item()
    rel_err = abs_err / (expected.abs().max().item() + 1e-12)
    assert rel_err < 1e-2, (
        f"fusion mismatch: rel_err={rel_err:.3e} (abs {abs_err:.3e}). Verify the transform orientation."
    )
    print(f"  fusion test passed: rel_err={rel_err:.3e}")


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

    import numpy as np
    from datasets import load_dataset
    from huggingface_hub import HfApi

    MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
    DATASET = "Open-Orca/SlimOrca"
    N_VALUES = (2, 4, 8)
    LENGTHS = [512, 1024]
    DECODE, REPEATS, BATCH_SIZE = 64, 3, 8
    SEED, MAX_LEN, N_CALIB = 0, 1024, 8000
    PROFILE_BATCH, FIT_BATCH = 8, 4
    LORP_SAMPLES, LORP_K = 256, 4
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    api = HfApi(token=False)
    revision = api.model_info(MODEL_ID).sha
    data_revision = api.dataset_info(DATASET).sha
    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=revision, token=False)
    L, d = cfg.num_hidden_layers, cfg.hidden_size
    assert cfg.model_type == "llama" and L == 32
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, token=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = tok.truncation_side = "right"
    output_dir = Path("efficiency")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / datetime.now(timezone.utc).strftime(
        "llama31_efficiency_%Y%m%dT%H%M%S%fZ.json"
    )

    def load_gpu():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=revision,
            token=False,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        assert all(t.device == device for t in model.parameters())
        assert all(t.device == device for t in model.buffers())
        return model

    def calibration_rows():
        ds = load_dataset(DATASET, split="train", revision=data_revision, token=False)
        ds = ds.shuffle(seed=SEED).select(range(N_CALIB))
        roles = {"system": "system", "human": "user", "gpt": "assistant"}
        rows = []
        for row in ds:
            messages = [
                {"role": roles[t["from"]], "content": t["value"]}
                for t in row["conversations"]
            ]
            ids = tok.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=False,
                truncation=True,
                max_length=MAX_LEN,
            )
            assert ids and ids[0] == tok.bos_token_id
            rows.append(ids)
        return rows

    def batches(rows, size):
        for start in range(0, len(rows), size):
            if start % 400 == 0:
                print(f"Calibration {start}/{len(rows)}", flush=True)
            yield tok.pad(
                {"input_ids": rows[start : start + size]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(device)

    @torch.no_grad()
    def select_cuts(model, rows):
        totals = {n: torch.zeros(L - n, dtype=torch.float64) for n in N_VALUES}
        for enc in batches(rows, PROFILE_BATCH):
            h = torch.stack(residual_states(model, enc, last_only=True)[1:])
            for n in N_VALUES:
                totals[n] += angular(h[:-n], h[n:]).double().sum(dim=1)
        if not all(torch.isfinite(v).all() for v in totals.values()):
            raise ValueError("Nonfinite angular distances")
        return {n: int(v.argmin()) for n, v in totals.items()}

    @torch.no_grad()
    def fit_transforms(model, rows, cuts):
        # Share each dense forward pass across depths and accumulate separate normal equations.
        def matrix():
            return torch.zeros(d, d, dtype=torch.float64, device=device)

        systems = {n: (matrix(), matrix()) for n in cuts}
        boundaries = {j for n, i in cuts.items() for j in (i + 1, i + 1 + n)}
        cache, handles = {}, []
        count = 0
        try:
            for i in set(cuts.values()):
                handles.append(
                    model.model.layers[i].mlp.register_forward_hook(
                        lambda m, args, out, i=i: cache.__setitem__(i, out)
                    )
                )
            for enc in batches(rows, FIT_BATCH):
                states = residual_states(model, enc, boundaries)
                mask = enc["attention_mask"].bool()
                count += int(mask.sum())
                for n, i in cuts.items():
                    M = cache[i].float()
                    R = states[i + 1 + n].float() - states[i + 1].float() + M
                    X, Y = M[mask].double(), R[mask].double()
                    gram, target = systems[n]
                    gram.add_(X.T @ X)
                    target.add_(X.T @ Y)
                    del M, R, X, Y
                cache.clear()
                del states
        finally:
            for handle in handles:
                handle.remove()
        transforms = {}
        for n, (gram, target) in systems.items():
            T = torch.linalg.solve(gram, target)
            if (
                count < d
                or not torch.isfinite(T).all()
                or not torch.isfinite(torch.linalg.cond(gram))
            ):
                raise ValueError(f"Invalid ReplaceMe fit for N={n}")
            transforms[n] = T.cpu()
        return transforms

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

    def prepare():
        rows = calibration_rows()
        model = load_gpu()
        cuts = select_cuts(model, rows)
        similarity = layer_similarity(
            model, [torch.tensor([ids]) for ids in rows[:LORP_SAMPLES]]
        )
        drops = {n: lorp_select(similarity, n, K=LORP_K)[2] for n in N_VALUES}
        print("UIDL / ReplaceMe anchors", cuts, "LoRP removals", drops, flush=True)
        transforms = fit_transforms(model, rows, cuts)
        return cuts, drops, transforms, rows[:2]

    cuts, lorp_drops, transforms, test_rows = prepare()
    gc.collect()
    torch.cuda.empty_cache()

    def profile(model, tokenizer, length, decode_tokens, batch_size=BATCH_SIZE):
        device = model.device
        # Unpadded synthetic inputs keep the token count fixed across variants.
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

    def load_arm(method, n):
        model = load_gpu()
        drop = []
        if method == "lorp":
            drop = lorp_drops[n]
        elif method in ("uidl", "replaceme"):
            i = cuts[n]
            drop = list(range(i + 1, i + 1 + n))
            if method == "replaceme":
                test_fusion(model, i, transforms[n], next(batches(test_rows, 2)))
        assert len(drop) == len(set(drop)) == n and all(0 < j < L for j in drop)
        if drop:
            delete_layers(model, drop)
        assert len(model.model.layers) == model.config.num_hidden_layers == L - n
        assert all(b.self_attn.layer_idx == j for j, b in enumerate(model.model.layers))
        return model, drop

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
        results=[],
    )
    report.update(
        model_revision=revision,
        dataset=DATASET,
        dataset_revision=data_revision,
        calibration_samples=N_CALIB,
        max_length=MAX_LEN,
        seed=SEED,
        anchors=cuts,
        lorp_samples=LORP_SAMPLES,
        lorp_clusters=LORP_K,
    )
    arms = [("dense", 0)] + [
        (m, n) for n in N_VALUES for m in ("uidl", "replaceme", "lorp")
    ]
    total = len(arms) * len(LENGTHS)
    started = time.perf_counter()
    for method, n in arms:
        model, removed_layers = load_arm(method, n)
        gc.collect()
        torch.cuda.empty_cache()
        for length in LENGTHS:
            print(method, n, length, flush=True)
            profile(
                model, tok, length, DECODE, BATCH_SIZE
            )  # Exclude the warm-up pass from timing.
            runs = [
                profile(model, tok, length, DECODE, BATCH_SIZE) for _ in range(REPEATS)
            ]
            median = statistics.median
            row = dict(
                method=method,
                removed_blocks=n,
                source=MODEL_ID,
                removed_layers=removed_layers,
                layers=len(model.model.layers),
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
