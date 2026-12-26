"""Benchmark dense, UIDL, and ReplaceMe variants of Qwen3-8B."""

import torch

from common.efficiency import memory_by_device, synchronize
from common.modeling import delete_blocks, fuse_lt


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
    MODEL_ID = "Qwen/Qwen3-8B"
    CUTS = {2: 29, 4: 14, 9: 8}
    LENGTHS = [512, 1024]
    DECODE = 64
    REPEATS = 3
    SEED, MAX_LEN, BATCH_SIZE = 0, 512, 8
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    d = cfg.hidden_size
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    CHECKPOINTS = args.checkpoints
    for checkpoint in CHECKPOINTS.values():
        if not (Path(checkpoint) / "config.json").is_file():
            raise FileNotFoundError(f"Missing checkpoint config in {checkpoint}")
    output_dir = Path("efficiency")
    output_dir.mkdir(exist_ok=True)
    output = output_dir / datetime.now(timezone.utc).strftime(
        "qwen_efficiency_%Y%m%dT%H%M%S%fZ.json"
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

    def fit_lt_ls(model, loader, i_star, n, alpha):
        assert alpha >= 0, "alpha must be non-negative"
        L_local = model.config.num_hidden_layers
        assert i_star + 1 + n <= L_local - 1, (
            f"i_star={i_star}, n={n}, L={L_local}: target index {i_star + 1 + n} must be <= {L_local - 1}. "
            "hidden_states[L] is post-final-norm."
        )
        MtM = torch.zeros(d, d, dtype=torch.float64, device="cpu")
        MtR = torch.zeros(d, d, dtype=torch.float64, device="cpu")
        cache = {}
        hook = model.model.layers[i_star].mlp.register_forward_hook(
            lambda m, inp, out: cache.__setitem__("M", out)
        )
        n_tokens = 0
        try:
            for batch in loader:
                with torch.no_grad():
                    hs = model.model(
                        **batch, output_hidden_states=True, use_cache=False
                    ).hidden_states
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
                M_ = M[mask].double().cpu()
                R_ = R[mask].double().cpu()
                MtM += M_.T @ M_
                MtR += M_.T @ R_
                n_tokens += M_.shape[0]
                cache.clear()
        finally:
            hook.remove()
        assert n_tokens > 0, "no tokens accumulated — calibration loader was empty"
        print(f"  tokens accumulated: {n_tokens:,}")
        T = torch.linalg.solve(
            MtM + alpha * torch.eye(d, device="cpu", dtype=torch.float64), MtR
        )
        return T.double().cpu()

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

    def load_gpu(path):
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()
        assert all(p.device == device for p in model.parameters()), (
            "Expected all weights on cuda:0"
        )
        assert all(b.device == device for b in model.buffers()), (
            "Expected all buffers on cuda:0"
        )
        return model

    def load_arm(method, n):
        arm = f"{method}_n{n}"
        candidates = [Path("work") / arm, Path("model_work") / arm]
        path = CHECKPOINTS.get(arm) or next(
            (p for p in candidates if (p / "config.json").exists()), None
        )
        model = load_gpu(path or MODEL_ID)
        if n and path is None:
            if method == "replaceme":
                loader = make_loader(load_calibration(1000))
                transform = fit_lt_ls(model, loader, CUTS[n], n, alpha=0.0)
                test_fusion(model, CUTS[n], transform, next(iter(loader)))
            delete_blocks(model, CUTS[n], n)
        assert len(model.model.layers) == cfg.num_hidden_layers - n
        assert model.config.model_type == "qwen3"
        return model, str(path or MODEL_ID)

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
    started = time.perf_counter()
    for method, n in [("dense", 0)] + [
        (m, n) for n in CUTS for m in ("uidl", "replaceme")
    ]:
        model, source = load_arm(method, n)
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
                source=source,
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
                f"Finished {len(report['results'])}/14 workloads in {(time.perf_counter() - started) / 60:.1f} min",
                flush=True,
            )
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2))
            tmp.replace(output)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(output)
    print(output.read_text())
