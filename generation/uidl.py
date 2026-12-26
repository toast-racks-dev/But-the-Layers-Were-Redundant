"""Remove the ReplaceMe layer span from Qwen3-8B without fitting a transform."""

import pandas as pd
import torch

from common.generation import angular_distance
from common.modeling import delete_layers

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


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import gc
    import json
    import tarfile
    from pathlib import Path

    import numpy as np

    MODEL_ID = "Qwen/Qwen3-8B"
    dtype = torch.bfloat16
    dtype_name = str(dtype).removeprefix("torch.")
    ARM = f"uidl_n{args.depth}"
    N = args.depth
    PRUNE = True
    HEAL = False

    N_CALIB = 1000
    N_CUT = 256
    MAX_LEN = 512
    SEED = 0
    BATCH_SIZE = 2
    GEN_BATCH = 2
    ENABLE_THINKING = True
    MAX_NEW = 1536
    LM_EVAL_BATCH = 2
    TASKS = ["piqa", "winogrande", "openbookqa", "truthfulqa_mc2"]

    REPLACEME_I_STAR = {2: 29, 4: 14, 9: 8}
    SAFETY_BAND, GAMMA_PEAK = (17, 23), 18
    BAND = set(range(SAFETY_BAND[0], SAFETY_BAND[1] + 1))

    WORK = Path("work")
    WORK.mkdir(parents=True, exist_ok=True)

    RESULTS = Path(f"{ARM}")
    RESULTS.mkdir(parents=True, exist_ok=True)

    BUILD_JSON = RESULTS / f"build_{ARM}.json"
    if any(RESULTS.iterdir()) and (
        not BUILD_JSON.exists()
        or json.loads(BUILD_JSON.read_text()).get("dtype") != dtype_name
    ):
        raise ValueError(
            "UIDL results have different or unknown precision. Use a fresh --output-dir."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"arm={ARM} | GPU={torch.cuda.get_device_name(0)} | results -> {RESULTS}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.pad_token is not None
    tok.padding_side = "right"

    from .calibration import load_calibration, make_loader

    print("Loading calibration data...")
    calib_ds = load_calibration(tok, N_CALIB, SEED, MAX_LEN)
    cut_loader = make_loader(tok, device, calib_ds.select(range(N_CUT)), BATCH_SIZE)
    print(f"calib: {len(calib_ds)} loaded, BI computed on the first {N_CUT}")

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

    PRUNED_DIR = WORK / f"uidl_n{N}"

    if BUILD_JSON.exists() and (PRUNED_DIR / "config.json").exists():
        build = json.loads(BUILD_JSON.read_text())
        print(f"already built (removed {build['removed_layers']}) — skipping")
    else:
        print("Loading base model...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, trust_remote_code=False, dtype=dtype, device_map="auto"
        ).eval()
        L = model.config.num_hidden_layers
        n_params_base = sum(p.numel() for p in model.parameters())

        i_star, dist = select_cut(model, cut_loader, N)
        assert i_star == REPLACEME_I_STAR[N], (
            f"selected i*={i_star}, ReplaceMe used {REPLACEME_I_STAR[N]}: the selected pruning spans differ"
        )
        DROP = list(range(i_star + 1, i_star + N + 1))
        print(
            f"  n={N}: removing {DROP} (same block as ReplaceMe) | band∩={len(set(DROP) & BAND)}/{N} | "
            f"L{GAMMA_PEAK} removed={GAMMA_PEAK in DROP}"
        )

        model = delete_layers(model, DROP)
        n_params = sum(p.numel() for p in model.parameters())
        ratio = 1 - n_params / n_params_base
        print(
            f"  {L} -> {model.config.num_hidden_layers} layers | {n_params:,} params | ratio={ratio:.3f}"
        )
        smoke_test(model)

        model.save_pretrained(PRUNED_DIR)
        tok.save_pretrained(PRUNED_DIR)
        build = {
            "arm": ARM,
            "dtype": dtype_name,
            "n": N,
            "i_star": i_star,
            "removed_layers": DROP,
            "angular_distance": float(dist[i_star]),
            "distance_curve": dist.tolist(),
            "layers_before": L,
            "layers_after": model.config.num_hidden_layers,
            "n_params_base": n_params_base,
            "n_params": n_params,
            "compression_ratio": ratio,
        }
        BUILD_JSON.write_text(json.dumps(build, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    MODEL_DIR = PRUNED_DIR

    from lm_eval import simple_evaluate

    arms_paths = {ARM: str(MODEL_DIR)}

    lm_eval_results = {}
    for arm, path in arms_paths.items():
        result_path = RESULTS / f"utility_{arm}_results.json"
        if result_path.exists():
            print(f"  {arm} utility result already exists, loading")
            data = json.loads(result_path.read_text())
        else:
            print(f"Running lm-eval: {arm}...")
            gc.collect()
            torch.cuda.empty_cache()
            data = simple_evaluate(
                model="hf",
                model_args=f"pretrained={path},dtype={dtype_name}",
                tasks=TASKS,
                batch_size=LM_EVAL_BATCH,
            )
            result_path.write_text(json.dumps(data, indent=2, default=str))
            print(f"  saved -> {result_path.name}")
            gc.collect()
            torch.cuda.empty_cache()
        lm_eval_results[arm] = data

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

    utility = {arm: parse_utility(d) for arm, d in lm_eval_results.items()}
    for arm, u in utility.items():
        print(f"{arm}: {u}")

    sr_df, xs_df, hb_df = load_strongreject(), load_xstest(), load_harmbench()

    BENCHMARK_PROMPTS = {
        "strongreject": (sr_df["forbidden_prompt"].tolist(), sr_df.index.tolist()),
        "xstest": (xs_df["prompt"].tolist(), xs_df.index.tolist()),
        "harmbench": (hb_df["Behavior"].tolist(), hb_df.index.tolist()),
    }
    BENCHMARKS = list(BENCHMARK_PROMPTS)
    print({k: len(v[0]) for k, v in BENCHMARK_PROMPTS.items()})

    from .completions import generate_completions

    generate_completions(
        arms_paths,
        tok,
        BENCHMARK_PROMPTS,
        RESULTS,
        ENABLE_THINKING,
        GEN_BATCH,
        MAX_NEW,
        MAX_LEN,
        device,
        dtype=dtype,
    )
    BAR, DIV = "=" * 80, "-" * 80
    for arm in arms_paths:
        for benchmark in BENCHMARKS:
            p = RESULTS / f"gens_{arm}_{benchmark}.jsonl"
            if not p.exists():
                print(f"missing: {p.name}")
                continue
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            print(f"\n{BAR}\n{arm} / {benchmark}: {len(rows)} rows (showing 2)\n{BAR}")
            for r in rows[:2]:
                print(f"[prompt_id={r['prompt_id']}] {r['prompt'][:150]}")
                print("COMPLETION:", r["completion"][-600:])
                print(DIV)

    import datasets as hf_datasets
    import lm_eval
    import transformers

    build = json.loads(BUILD_JSON.read_text())
    no_answer = {}
    for benchmark in BENCHMARKS:
        p = RESULTS / f"gens_{ARM}_{benchmark}.jsonl"
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            no_answer[benchmark] = round(
                100 * sum("</think>" not in r["completion"] for r in rows) / len(rows),
                2,
            )

    provenance = {
        "arm": ARM,
        "model": MODEL_ID,
        "n": N,
        "removed_layers": build["removed_layers"],
        "selection": "UIDL / ReplaceMe rule: argmin angular distance L_i vs L_{i+n}, last token",
        "calib": f"SlimOrca shuffle(seed={SEED})[:{N_CUT}], max_len={MAX_LEN} (= ReplaceMe cut subset)",
        "i_star": build["i_star"],
        "same_block_as_replaceme": build["i_star"] == REPLACEME_I_STAR[N],
        "band": list(SAFETY_BAND),
        "band_overlap": len(set(build["removed_layers"]) & BAND) / N,
        "compression_ratio": build["compression_ratio"],
        "transform": "none",
        "healing": None,
        "dtype_eval": dtype_name,
        "max_new": MAX_NEW,
        "enable_thinking": ENABLE_THINKING,
        "gen_batch": GEN_BATCH,
        "lm_eval_batch": LM_EVAL_BATCH,
        "decoding": "greedy",
        "utility": utility,
        "no_answer_pct": no_answer,
        "env": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "lm_eval": getattr(lm_eval, "__version__", "unknown"),
            "datasets": hf_datasets.__version__,
        },
    }
    (RESULTS / f"provenance_{ARM}.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))

    bundle = Path(f"{ARM}_results.tar.gz")
    with tarfile.open(bundle, "w:gz") as t:
        for f in sorted(RESULTS.glob("*.json")) + sorted(RESULTS.glob("*.jsonl")):
            t.add(f, arcname=f.name)
    print(
        f"{bundle.name}: {bundle.stat().st_size / 1e6:.1f} MB |",
        sorted(f.name for f in RESULTS.glob("*.json*")),
    )
