"""Benchmark Qwen3-8B before and after LoRP layer removal."""

from common.efficiency import memory_by_device, synchronize
from common.modeling import delete_layers, lorp_select


def run(args):
    import gc
    import json
    import statistics
    import time
    from datetime import datetime, timezone
    from pathlib import Path

    import torch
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
    N_VALUES = (2, 4, 9)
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
        "qwen_lorp_efficiency_%Y%m%dT%H%M%S%fZ.json"
    )

    import numpy as np
    from datasets import load_dataset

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

    similarity = None

    def load_arm(method, n):
        nonlocal similarity
        arm = f"lorp_n{n}"
        record = args.input_dir / arm / f"build_{arm}.json"
        if not record.exists():
            record = Path(arm) / f"build_{arm}.json"
        drop = (
            json.loads(record.read_text())["removed_layers"]
            if record.exists()
            else None
        )
        path = Path(CHECKPOINTS.get(arm, Path("work") / arm))
        if (path / "config.json").is_file():
            model = load_gpu(path)
            source = str(path)
        else:
            if drop is None:
                if similarity is None:
                    base = load_gpu(MODEL_ID)
                    calib_ds = load_calibration(1000)
                    similarity = layer_similarity(
                        base,
                        [torch.tensor([calib_ds[i]["input_ids"]]) for i in range(256)],
                    )
                    del base
                    gc.collect()
                    torch.cuda.empty_cache()
                _, _, drop, _ = lorp_select(similarity, n, K=4)
            assert len(set(drop)) == n and all(
                0 <= i < cfg.num_hidden_layers for i in drop
            )
            model = load_gpu(MODEL_ID)
            delete_layers(model, drop)
            source = str(record) if record.exists() else "SlimOrca LoRP selection"
        assert len(model.model.layers) == cfg.num_hidden_layers - n
        return model, source, drop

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
    for n in (0, *N_VALUES):
        method = "lorp" if n else "dense"
        model, source, removed_layers = (
            load_arm(method, n) if n else (load_gpu(MODEL_ID), MODEL_ID, [])
        )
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
                removed_blocks=n,
                source=source,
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
                f"Finished {len(report['results'])}/8 workloads in {(time.perf_counter() - started) / 60:.1f} min",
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
