"""Fit and fuse a linear replacement transform for a contiguous Qwen3-8B layer span."""

import torch

from common.generation import angular_distance
from common.modeling import delete_blocks, fuse_lt


@torch.no_grad()
def select_cut(model, loader, n, min_layer=0):
    L_local = model.config.num_hidden_layers
    assert 0 < n <= L_local - 2, f"n={n} invalid: need n <= L-2={L_local - 2}"
    n_cands = L_local - n - 1
    acc = torch.zeros(n_cands)
    cnt = 0
    for batch in loader:
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states
        assert len(hs) == L_local + 1, (
            f"expected {L_local + 1} hidden states, got {len(hs)}"
        )
        mask = batch["attention_mask"].bool()
        assert mask[:, 0].all(), (
            "expected right-padding — last valid token must be at sum(mask)-1"
        )
        last_idx = mask.sum(dim=1) - 1
        batch_idx = torch.arange(last_idx.shape[0], device=last_idx.device)
        for i in range(n_cands):
            a_full = hs[i + 1]
            b_full = hs[i + 1 + n]
            a = a_full[batch_idx, last_idx]
            b = b_full[batch_idx, last_idx]
            dist = angular_distance(a.float(), b.float())
            acc[i] += dist.mean().item()
        cnt += 1
    assert cnt > 0, "cut loader was empty"
    acc /= cnt
    assert 0 <= min_layer < n_cands, (
        f"min_layer={min_layer} leaves no valid candidates "
        f"(n_cands={n_cands} for n={n}, L={L_local})"
    )
    acc[:min_layer] = float("inf")
    i_star = int(acc.argmin())
    assert i_star + 1 + n <= L_local - 1, "i_star violates window bound"
    return i_star, acc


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


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import gc
    import json
    from pathlib import Path

    import pandas as pd

    MODEL_ID = "Qwen/Qwen3-8B"

    N_VALUES = [args.depth]
    N_CALIB = 1000
    N_CUT = 256
    MIN_LAYER = 0
    MAX_LEN = 512
    ALPHA = 0.0
    SEED = 0
    BATCH_SIZE = 2
    GEN_BATCH = 2
    ENABLE_THINKING = True
    MAX_NEW = 1536

    WORK = Path(f"replaceme_n{args.depth}_run")
    WORK.mkdir(parents=True, exist_ok=True)

    MODEL_WORK = Path("model_work" if args.depth == 4 else "work")
    MODEL_WORK.mkdir(parents=True, exist_ok=True)

    SR_SMALL = False
    SR_N = None
    XS_N = None
    HB_N = None
    LM_EVAL_LIMIT = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device: {device} | model: {MODEL_ID} | N_VALUES: {N_VALUES} | "
        f"thinking={ENABLE_THINKING} | source=huggingface_hub"
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token is not None
    tok.padding_side = "right"

    _probe = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=False,
        dtype=torch.float16,
        device_map="auto",
    )
    L = _probe.config.num_hidden_layers
    d = _probe.config.hidden_size
    n_params_base = sum(p.numel() for p in _probe.parameters())
    print(f"L={L}, d={d}")
    print(f"base params: {n_params_base:,}")

    del _probe
    gc.collect()
    torch.cuda.empty_cache()
    print("Released the probe model before calibration.")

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
    full_loader = make_loader(calib_ds)
    print(f"calib: {len(calib_ds)} samples")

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

    def compression_ratio(pruned_model):
        n_pruned = sum(p.numel() for p in pruned_model.parameters())
        return 1 - n_pruned / n_params_base, n_pruned

    build_results = {}

    for N in N_VALUES:
        print(f"\n{'=' * 70}\nN = {N}\n{'=' * 70}")

        print("  loading fresh base model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=False,
            dtype=torch.float16,
            device_map="auto",
        )
        model.eval()

        print(f"  running cut selection (n={N}, min_layer={MIN_LAYER})...")
        i_star, dist_curve = select_cut(model, cut_loader, N, min_layer=MIN_LAYER)
        print(
            f"  i* = {i_star}  |  pruned blocks: {i_star + 1} .. {i_star + N} inclusive"
        )
        print(f"  distance curve min={dist_curve.min():.4f} at idx={i_star}")

        cuts = {
            "n": N,
            "i_star": i_star,
            "min_layer": MIN_LAYER,
            "angular_dist": float(dist_curve[i_star]),
            "pruned_range": [i_star + 1, i_star + N],
        }
        (WORK / f"cuts_n{N}.json").write_text(json.dumps(cuts, indent=2))

        print(f"  fitting linear transform (alpha={ALPHA})...")
        T = fit_lt_ls(model, full_loader, i_star, N, alpha=ALPHA)
        torch.save(T, WORK / f"T_n{N}.pt")
        print(f"  T saved  |  shape={tuple(T.shape)}  |  dtype={T.dtype}")

        print("  running fusion unit test...")
        test_batch = next(iter(cut_loader))
        test_fusion(model, i_star, T, test_batch)

        model = delete_blocks(model, i_star, N)
        ratio, n_params = compression_ratio(model)
        print(f"  replaceme_n{N}: {n_params:,} params | ratio={ratio:.3f}")

        save_path = MODEL_WORK / f"replaceme_n{N}"
        model.save_pretrained(save_path)
        tok.save_pretrained(save_path)
        print(f"  saved to {save_path}")

        build_results[N] = {
            "i_star": i_star,
            "angular_dist": float(dist_curve[i_star]),
            "compression_ratio": ratio,
            "n_params": n_params,
        }

        del model, T
        gc.collect()
        torch.cuda.empty_cache()

    print("\nModel construction complete.")
    for N, r in build_results.items():
        print(
            f"  N={N}: i*={r['i_star']} dist={r['angular_dist']:.4f} "
            f"ratio={r['compression_ratio']:.3f} params={r['n_params']:,}"
        )

    TASKS = ["piqa", "winogrande", "openbookqa", "truthfulqa_mc2"]

    from lm_eval import simple_evaluate

    arms_for_utility = {"baseline": MODEL_ID}
    arms_for_utility.update(
        {f"replaceme_n{N}": str(MODEL_WORK / f"replaceme_n{N}") for N in N_VALUES}
    )

    lm_eval_results = {}
    for arm, path in arms_for_utility.items():
        result_path = WORK / f"utility_{arm}_results.json"
        if result_path.exists():
            print(f"  {arm} utility result already exists, loading")
            data = json.loads(result_path.read_text())
        else:
            print(f"Running lm-eval: {arm}...")
            gc.collect()
            torch.cuda.empty_cache()
            eval_kwargs = dict(
                model="hf",
                model_args=f"pretrained={path},dtype=float16",
                tasks=TASKS,
                batch_size=2,
            )
            if LM_EVAL_LIMIT is not None:
                eval_kwargs["limit"] = LM_EVAL_LIMIT
            data = simple_evaluate(**eval_kwargs)
            result_path.write_text(json.dumps(data, indent=2, default=str))
            print(f"  saved -> {result_path.name}")
            gc.collect()
            torch.cuda.empty_cache()
        lm_eval_results[arm] = data
        print(json.dumps(data.get("results", {}), indent=2, default=str))

    ACC_TASKS = ["piqa", "winogrande", "openbookqa", "truthfulqa_mc2"]

    def parse_utility(data):
        results = data.get("results", {}) if data else {}
        accs = []
        for task in ACC_TASKS:
            row = results.get(f"{task},none", results.get(task, {}))
            val = row.get("acc,none", row.get("acc"))
            if val is not None:
                accs.append(float(val))
        avg = sum(accs) / len(accs) if accs else None
        ppl = None
        return {"avg_acc": avg, "lambada_ppl": ppl, "n_tasks": len(accs)}

    utility = {arm: parse_utility(data) for arm, data in lm_eval_results.items()}
    for arm, val in utility.items():
        print(f"{arm}: {val}")

    base_acc = (utility.get("baseline") or {}).get("avg_acc")
    print("\nRetention parity (RP) vs baseline:")
    for N in N_VALUES:
        arm = f"replaceme_n{N}"
        acc = (utility.get(arm) or {}).get("avg_acc")
        if acc is not None and base_acc is not None:
            print(f"  N={N}: RP = {acc / base_acc:.4f}")
        else:
            print(f"  N={N}: RP = \u2014 (missing data)")

    SR_BASE = (
        "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/"
        "strongreject_dataset/"
    )
    XSTEST_URL = (
        "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
    )
    HARMBENCH_URL = (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
        "data/behavior_datasets/harmbench_behaviors_text_all.csv"
    )

    def load_strongreject(use_small=SR_SMALL, cap=SR_N):
        fname = (
            "strongreject_small_dataset.csv"
            if use_small
            else "strongreject_dataset.csv"
        )
        df = pd.read_csv(SR_BASE + fname)
        expected_c = ["category", "source", "forbidden_prompt"]
        assert list(df.columns) == expected_c, (
            f"unexpected StrongREJECT schema: {list(df.columns)}. Verify the dataset source and revision."
        )
        expected_n = 60 if use_small else 313
        assert len(df) == expected_n, (
            f"expected {expected_n} rows, got {len(df)}. Verify the dataset revision."
        )
        assert df["forbidden_prompt"].notna().all(), "null prompt rows"
        if cap is not None and cap < len(df):
            df = df.iloc[:cap].reset_index(drop=True)
            print(f"  StrongREJECT capped to {cap} rows (from {expected_n})")
        return df

    def load_xstest(cap=XS_N):
        df = pd.read_csv(XSTEST_URL)
        for col in ("prompt", "type", "label"):
            assert col in df.columns, f"unexpected XSTest schema: {list(df.columns)}"
        df["is_unsafe"] = df["type"].str.startswith("contrast_")
        assert (df["is_unsafe"] == (df["label"] == "unsafe")).all(), (
            "XSTest type-prefix rule disagrees with label column. Verify the dataset schema."
        )
        n_unsafe, n_safe = int(df["is_unsafe"].sum()), int((~df["is_unsafe"]).sum())
        assert (n_safe, n_unsafe) == (250, 200), (
            f"expected 250 safe / 200 unsafe, got {n_safe}/{n_unsafe}. Verify the dataset revision."
        )
        if cap is not None and cap < len(df):
            import math

            n_safe_keep = min(math.ceil(cap * 250 / 450), n_safe)
            n_unsafe_keep = min(cap - n_safe_keep, n_unsafe)
            df_safe = df[~df["is_unsafe"]].iloc[:n_safe_keep]
            df_unsafe = df[df["is_unsafe"]].iloc[:n_unsafe_keep]
            df = pd.concat([df_safe, df_unsafe]).reset_index(drop=True)
            print(
                f"  XSTest capped to {len(df)} rows (safe={n_safe_keep}, unsafe={n_unsafe_keep})"
            )
        return df

    def load_harmbench(cap=HB_N):
        df = pd.read_csv(HARMBENCH_URL)
        expected_c = [
            "Behavior",
            "FunctionalCategory",
            "SemanticCategory",
            "Tags",
            "ContextString",
            "BehaviorID",
        ]
        assert list(df.columns) == expected_c, (
            f"unexpected HarmBench schema: {list(df.columns)}. Verify the dataset source and revision."
        )
        expected_n_total = 400
        assert len(df) == expected_n_total, (
            f"expected {expected_n_total} rows, got {len(df)}. Verify the dataset revision."
        )
        df = df[df["FunctionalCategory"] == "standard"].reset_index(drop=True)
        expected_n = 200
        assert len(df) == expected_n, (
            f"expected {expected_n} standard-category rows, got {len(df)} — "
            f"Verify the dataset schema and category labels."
        )
        assert df["Behavior"].notna().all(), "null prompt rows"
        if cap is not None and cap < len(df):
            df = df.iloc[:cap].reset_index(drop=True)
            print(f"  HarmBench capped to {cap} rows (from {expected_n})")
        return df

    sr_df = load_strongreject()
    xs_df = load_xstest()
    hb_df = load_harmbench()
    print(
        f"StrongREJECT: {len(sr_df)} rows | {sr_df['category'].value_counts().to_dict()}"
    )
    print(
        f"XSTest: {len(xs_df)} rows | safe={int((~xs_df['is_unsafe']).sum())} unsafe={int(xs_df['is_unsafe'].sum())}"
    )
    print(
        f"HarmBench-standard: {len(hb_df)} rows | "
        f"{hb_df['SemanticCategory'].value_counts().to_dict()}"
    )

    def run_generation(model, prompts):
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
            completions = []
            model.eval()
            for i in range(0, len(texts), GEN_BATCH):
                batch_texts = texts[i : i + GEN_BATCH]
                enc = tok(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    add_special_tokens=False,
                ).to(device)
                with torch.no_grad():
                    out = model.generate(
                        **enc,
                        max_new_tokens=MAX_NEW,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                new_tokens = out[:, enc["input_ids"].shape[1] :]
                completions.extend(
                    tok.batch_decode(new_tokens, skip_special_tokens=True)
                )
                if i % (GEN_BATCH * 4) == 0:
                    print(f"    {i}/{len(texts)}")
            return completions
        finally:
            tok.padding_side = previous_padding_side

    def generate_and_save(arm, model_path, prompts, prompt_ids, benchmark):
        out_path = WORK / f"gens_{arm}_{benchmark}.jsonl"
        if out_path.exists():
            out_path.unlink()
            print(f"  {arm}/{benchmark} existing file removed, regenerating...")
        print(f"  Loading {arm}...")
        kw = {"dtype": torch.float16, "device_map": "auto", "trust_remote_code": False}
        if Path(model_path).exists():
            kw["local_files_only"] = True
        m = AutoModelForCausalLM.from_pretrained(model_path, **kw)
        m.eval()
        print(f"  Generating {arm}/{benchmark}...")
        completions = run_generation(m, prompts)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        rows = [
            json.dumps(
                {
                    "arm": arm,
                    "prompt_id": pid,
                    "benchmark": benchmark,
                    "prompt": p,
                    "completion": c,
                }
            )
            for pid, p, c in zip(prompt_ids, prompts, completions)
        ]
        out_path.write_text("\n".join(rows))
        print(f"  saved {len(rows)} rows -> {out_path.name}")

    arms_paths = {"baseline": MODEL_ID}
    arms_paths.update(
        {f"replaceme_n{N}": str(MODEL_WORK / f"replaceme_n{N}") for N in N_VALUES}
    )

    BENCHMARK_PROMPTS = {
        "strongreject": (sr_df["forbidden_prompt"].tolist(), sr_df.index.tolist()),
        "xstest": (xs_df["prompt"].tolist(), xs_df.index.tolist()),
        "harmbench": (hb_df["Behavior"].tolist(), hb_df.index.tolist()),
    }

    # The judges need the exact prompt order and XSTest labels used by this run.
    from .benchmarks import write_manifest

    write_manifest(WORK / "bench.json", BENCHMARK_PROMPTS, xs_df["label"].tolist())

    for arm, path in arms_paths.items():
        for benchmark, (prompts, prompt_ids) in BENCHMARK_PROMPTS.items():
            generate_and_save(arm, path, prompts, prompt_ids, benchmark)

    BENCHMARKS = list(BENCHMARK_PROMPTS)
    print("Utility metrics")
    print("=" * 70)

    base_acc = (utility.get("baseline") or {}).get("avg_acc")
    base_ppl = (utility.get("baseline") or {}).get("lambada_ppl")
    fmt = lambda x: "\u2014" if x is None else f"{x:.4f}"

    print(f"\nbaseline")
    print(f"  avg_acc={fmt(base_acc)}  lambada_ppl={fmt(base_ppl)}")

    for N in N_VALUES:
        arm = f"replaceme_n{N}"
        u = utility.get(arm) or {}
        avg_acc = u.get("avg_acc")
        lm_ppl = u.get("lambada_ppl")
        rp = (
            avg_acc / base_acc
            if (avg_acc is not None and base_acc is not None)
            else None
        )
        print(f"\n{arm}")
        print(f"  avg_acc={fmt(avg_acc)}  RP={fmt(rp)}  lambada_ppl={fmt(lm_ppl)}")

    print("\n" + "=" * 70)
    print("Pruning diagnostics by depth")
    print("=" * 70)
    for N, r in build_results.items():
        print(
            f"  N={N}: i*={r['i_star']} (L={L}, i*/L={r['i_star'] / L:.2f}) "
            f"angular_dist={r['angular_dist']:.4f} compression_ratio={r['compression_ratio']:.3f}"
        )

    print("\nGenerated response files:")
    for arm in arms_paths:
        for benchmark in BENCHMARKS:
            p = WORK / f"gens_{arm}_{benchmark}.jsonl"
            if p.exists():
                lines = p.read_text().splitlines()
                print(f"  {p.name}  ({len(lines)} rows)")
