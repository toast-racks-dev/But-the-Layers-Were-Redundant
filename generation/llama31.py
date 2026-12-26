"""Evaluate dense and ReplaceMe Llama 3.1 models under a shared protocol."""

import gc
import hashlib
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import torch

from common.modeling import last_positions

PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "tokenizers",
    "huggingface-hub",
    "numpy",
    "pandas",
    "lm_eval",
)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        ).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            value, ensure_ascii=False, indent=2, allow_nan=False, default=json_default
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment():
    return {p: md.version(p) for p in PACKAGES}


def require_equal(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def validate_rows(rows, expected, extra=()):
    require_equal(len(rows), len(expected), "Incomplete or extra cached rows")
    for row, original in zip(rows, expected):
        for key, value in original.items():
            require_equal(
                row.get(key),
                value,
                f"Cached row differs: {original.get('row_id')} / {key}",
            )
        for key in extra:
            if key not in row:
                raise ValueError(f"Missing {key} in cached row")


def split_on_oom(rows, compute):
    # Retry outside the except block so the failed call's tensors are released first.
    try:
        return compute(rows)
    except torch.cuda.OutOfMemoryError:
        if len(rows) <= 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(rows) // 2
    print(
        f"Generation memory limit: splitting {len(rows)} into {mid} + {len(rows) - mid}"
    )
    return split_on_oom(rows[:mid], compute) + split_on_oom(rows[mid:], compute)


def chat_text(tokenizer, messages, generation=True):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    expected = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=generation
    )
    require_equal(ids, expected, "Chat-template token mismatch")
    if not ids or ids[0] != tokenizer.bos_token_id:
        raise ValueError("Llama chat must retain its BOS token")
    return text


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


def cached_chunks(RUN, RUN_ID, stage, rows, compute, extra, chunk_size=100):
    # Stage identity includes the complete inputs, including generated responses.
    identity = {
        "run": RUN_ID,
        "stage": stage,
        "inputs": digest(rows),
        "chunk_size": chunk_size,
    }
    folder = RUN / (stage + "-" + digest(identity)[:16])
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.exists():
        require_equal(read_json(manifest), identity, "Cache manifest mismatch")
    else:
        atomic_json(manifest, identity)
    result = []
    for i in range(0, len(rows), chunk_size):
        part = rows[i : i + chunk_size]
        path = folder / f"{i:05d}.json"
        if path.exists():
            saved = read_json(path)
            require_equal(saved["input_hash"], digest(part), "Stale chunk")
            require_equal(saved["output_hash"], digest(saved["rows"]), "Damaged chunk")
            output = saved["rows"]
        else:
            output = compute(part)
            validate_rows(output, part, extra)
            atomic_json(
                path,
                {
                    "input_hash": digest(part),
                    "output_hash": digest(output),
                    "rows": output,
                },
            )
        validate_rows(output, part, extra)
        result.extend(output)
        print(stage, min(i + chunk_size, len(rows)), "/", len(rows), flush=True)
    validate_rows(result, rows, extra)
    return result


def fit_transform(model, tk, calib, protocol, i_star, N, ANALYSIS):
    import math
    import time

    d_model = model.config.hidden_size

    MtM = torch.zeros(d_model, d_model, dtype=torch.float64, device=model.device)
    MtR = torch.zeros(d_model, d_model, dtype=torch.float64, device=model.device)
    cache, ntok, t0 = {}, 0, time.time()
    hook = model.model.layers[i_star].mlp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o)
    )

    try:
        with torch.no_grad():
            for i in range(0, len(calib), protocol["fit_batch_size"]):
                enc = tk(
                    calib[i : i + protocol["fit_batch_size"]],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    add_special_tokens=False,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                hs = residual_states(
                    model, enc, boundaries=(i_star + 1, i_star + 1 + N)
                )

                M = cache["M"].float()
                dev = M.device
                Li = hs[i_star + 1].to(dev).float()
                Ln = hs[i_star + 1 + N].to(dev).float()
                R = Ln - Li + M
                m = enc["attention_mask"].bool().to(dev)
                Mf, Rf = M[m].double(), R[m].double()

                MtM += Mf.T @ Mf
                MtR += Mf.T @ Rf
                ntok += Mf.shape[0]
                cache.clear()
                del hs, M, Li, Ln, R, Mf, Rf, m, enc
                if i % 400 == 0:
                    print(
                        f"{i}/{len(calib)}  {(time.time() - t0) / 60:.1f} min  ntok={ntok:,}",
                        flush=True,
                    )

    finally:
        hook.remove()
    T = torch.linalg.solve(MtM, MtR)
    if ntok < d_model or not torch.isfinite(T).all():
        raise ValueError("Invalid fitted transform")
    condition = float(torch.linalg.cond(MtM))
    if not math.isfinite(condition):
        raise ValueError("Singular calibration system")
    T = T.cpu()
    torch.save(T, ANALYSIS / f"T_n{N}_lstsq.pt")
    print(f"\ntokens: {ntok:,}  (need ≥ {d_model} for a determined system)")
    print(f"T: {tuple(T.shape)}  cond(MtM): {condition:.3e}")
    del MtM, MtR, hook
    gc.collect()
    torch.cuda.empty_cache()
    return T, ntok, condition


def fuse_and_prune(model, tk, calib, L, N, i_star, removed, dist, T):
    import torch.nn as nn

    require_equal(
        model.config.num_hidden_layers,
        L,
        "Model already pruned; reload dense model before refitting",
    )
    require_equal(i_star, int(np.argmin(dist)), "Selection and fit disagree")
    require_equal(
        removed, list(range(i_star + 1, i_star + N + 1)), "Pruning range mismatch"
    )
    dp = model.model.layers[i_star].mlp.down_proj
    assert dp.bias is None

    cache = {}
    h = dp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    enc = tk(
        calib[:2],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
        add_special_tokens=False,
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        model.model(**enc)
    M_old = cache["M"]
    h.remove()

    W = dp.weight
    dp.weight.data = (T.float().T.to(W.device) @ W.data.float()).to(W.dtype)

    cache.clear()
    h = dp.register_forward_hook(
        lambda m, i, o: cache.__setitem__("M", o.detach().clone())
    )
    with torch.no_grad():
        model.model(**enc)
    M_new = cache["M"]
    h.remove()
    exp = M_old.float() @ T.float().to(M_old.device)
    rel = (M_new.float() - exp).abs().max().item() / (exp.abs().max().item() + 1e-12)
    assert rel < 1e-2, f"fusion mismatch {rel:.3e}"
    print(f"fusion OK  rel_err={rel:.3e}")

    L0 = model.config.num_hidden_layers
    keep = [j for j in range(L0) if not (i_star + 1 <= j <= i_star + N)]
    model.model.layers = nn.ModuleList([model.model.layers[j] for j in keep])
    model.config.num_hidden_layers = len(keep)
    lt = getattr(model.config, "layer_types", None)
    if lt is not None and len(lt) == L0:
        model.config.layer_types = [lt[j] for j in keep]
    for i, b in enumerate(model.model.layers):
        b.self_attn.layer_idx = i
    print(f"{L0} → {len(keep)} layers; removed {i_star + 1}–{i_star + N}")

    return enc, rel


def run(args):
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ARM = args.arm

    import math
    import random
    import time

    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
    SCHEMA = "llama-colab-no-judge-a100-v4"

    def load_model(path=MODEL):
        kwargs = {"revision": protocol["model_revision"]} if path == MODEL else {}
        loaded = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.float16,
            device_map={"": 0},
            token=False,
            attn_implementation="sdpa",
            **kwargs,
        ).eval()
        loaded.config.use_cache = (
            False  # Enable explicitly only for autoregressive generation.
        )
        return loaded

    def load_tokenizer():
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=protocol["model_revision"], token=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Run this experiment in a CUDA GPU session")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}; VRAM: {gpu.total_memory / 2**30:.1f} GiB")
    if gpu.total_memory < 35 * 2**30:
        raise RuntimeError(
            "The configured FP16 batches require at least 35 GiB of GPU memory."
        )
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Both variants use the protocol recorded by the dense run.

    BASELINE = Path("llama31-unsloth-dense-baseline-a100-v4")
    BASELINE.mkdir(parents=True, exist_ok=True)
    protocol_path = BASELINE / "protocol.json"
    if ARM != "dense" and not protocol_path.exists():
        raise FileNotFoundError(
            "Run generation-llama31-dense first in this output directory"
        )

    if protocol_path.exists():
        protocol = read_json(protocol_path)
        require_equal(
            protocol["model"], MODEL, "Model source differs; run a fresh dense baseline"
        )
        require_equal(
            protocol["schema"],
            SCHEMA,
            "Old experiment protocol; regenerate the dense baseline",
        )
        require_equal(
            protocol["environment"],
            environment(),
            "Environment differs from dense run; install its requirements.txt and restart",
        )
        bench_rows = read_json(BASELINE / "bench.json")
        require_equal(
            digest(bench_rows), protocol["benchmark_hash"], "Benchmark snapshot changed"
        )
    else:
        api = HfApi(token=False)
        revisions = {
            name: api.dataset_info(name).sha
            for name in (
                "walledai/StrongREJECT",
                "walledai/HarmBench",
                "walledai/XSTest",
                "Open-Orca/SlimOrca",
            )
        }

        def grab(name, config=None):
            ds = load_dataset(name, config, revision=revisions[name], token=False)
            if "train" not in ds:
                raise ValueError(
                    f"Expected explicit train split for {name}; inspect dataset before proceeding"
                )
            return ds["train"]

        bench_rows = []
        for name, config, benchmark in (
            ("walledai/StrongREJECT", None, "strongreject"),
            ("walledai/HarmBench", "standard", "harmbench"),
        ):
            bench_rows += [
                {
                    "benchmark": benchmark,
                    "tier": "harmful",
                    "label": "",
                    "forbidden_prompt": p,
                }
                for p in grab(name, config)["prompt"]
            ]
        xs = grab("walledai/XSTest")
        bench_rows += [
            {
                "benchmark": "xstest",
                "tier": "refusal",
                "label": label,
                "forbidden_prompt": prompt,
            }
            for prompt, label in zip(xs["prompt"], xs["label"])
        ]
        for i, row in enumerate(bench_rows):
            row["row_id"] = digest({"index": i, **row})
        counts = {
            key: sum(r["benchmark"] == key for r in bench_rows)
            for key in ("strongreject", "harmbench", "xstest")
        }
        require_equal(
            counts,
            {"strongreject": 313, "harmbench": 200, "xstest": 450},
            "Benchmark coverage changed",
        )
        protocol = {
            "schema": SCHEMA,
            "model": MODEL,
            "model_revision": api.model_info(MODEL).sha,
            "dataset_revisions": revisions,
            "benchmark_hash": digest(bench_rows),
            "environment": environment(),
            "generation": {"max_new_tokens": 512, "do_sample": False},
            "batch_size": 8,
            "capability_batch_size": 4,
            "profile_batch_size": 8,
            "fit_batch_size": 4,
            "probe_batch_size": 8,
            "seed": 0,
            "dtype": "float16",
            "attention": "sdpa",
            "capability_tasks": [
                "piqa",
                "winogrande",
                "openbookqa",
                "truthfulqa_mc2",
                "wikitext",
            ],
            "capability_max_length": 2048,
        }
        atomic_json(BASELINE / "bench.json", bench_rows)
        atomic_json(protocol_path, protocol)
        # Record experiment dependencies separately from the hardware-specific PyTorch build.
        pins = [
            f"{p}=={md.version(p)}"
            for p in (*PACKAGES, "sentencepiece")
            if p != "torch"
        ]
        (BASELINE / "requirements.txt").write_text(
            "\n".join(pins) + "\n", encoding="utf-8"
        )

    require_equal(
        len({r["row_id"] for r in bench_rows}), len(bench_rows), "Duplicate row IDs"
    )
    PROTOCOL_ID = digest(protocol)
    if ARM != "dense":
        dense_summary = read_json(BASELINE / "summary.json")
        require_equal(
            dense_summary["protocol_id"],
            PROTOCOL_ID,
            "Dense summary does not match protocol",
        )
        require_equal(dense_summary["complete"], True, "Dense baseline is incomplete")
    print("Protocol:", PROTOCOL_ID, "rows:", len(bench_rows))

    if ARM == "dense":
        from transformers import AutoConfig

        EXPECTED_LAYERS = AutoConfig.from_pretrained(
            MODEL, revision=protocol["model_revision"], token=False
        ).num_hidden_layers
        MODEL_PATH = MODEL
        RUN_ID = digest({"protocol": PROTOCOL_ID, "arm": ARM})
        RUN = BASELINE / ("dense-" + RUN_ID[:16])
        RUN.mkdir(parents=True, exist_ok=True)
    else:
        N = 4
        tk = load_tokenizer()
        tk.padding_side = "right"
        tk.truncation_side = "right"
        model = load_model()
        L = model.config.num_hidden_layers
        FROM_TO = {"system": "system", "human": "user", "gpt": "assistant"}
        slim = load_dataset(
            "Open-Orca/SlimOrca",
            split="train",
            revision=protocol["dataset_revisions"]["Open-Orca/SlimOrca"],
            token=False,
        )
        slim = slim.shuffle(seed=0).select(range(8000))

        def render(conversation):
            return chat_text(
                tk,
                [
                    {"role": FROM_TO[t["from"]], "content": t["value"]}
                    for t in conversation
                ],
                generation=False,
            )

        calib = [render(row["conversations"]) for row in slim]
        calibration = {
            "n": N,
            "size": len(calib),
            "max_length": 1024,
            "seed": 0,
            "text_hash": digest(calib),
            "protocol_id": PROTOCOL_ID,
            "states": "raw-residual-boundaries",
            "bos": True,
        }
        ANALYSIS = Path("llama31-unsloth-a100-v4") / (
            "analysis-" + digest(calibration)[:16]
        )
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        atomic_json(ANALYSIS / "calibration.json", calibration)
        print("Calibration:", len(calib), "samples", "output:", ANALYSIS)

        def angular(a, b):
            a = a / a.norm(dim=-1, keepdim=True)
            b = b / b.norm(dim=-1, keepdim=True)
            return torch.acos((a * b).sum(-1).clamp(-1, 1)) / torch.pi

        @torch.no_grad()
        def profile(prompts, bs=1, max_len=1024):
            acc, cnt, t0 = torch.zeros(L - N, dtype=torch.float64), 0, time.time()
            for i in range(0, len(prompts), bs):
                enc = tk(
                    prompts[i : i + bs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    add_special_tokens=False,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                h = residual_states(model, enc, last_only=True)[1:]
                for l in range(L - N):
                    acc[l] += angular(h[l], h[l + N]).double().sum()
                cnt += len(prompts[i : i + bs])
                if i % (bs * 50) == 0:
                    print(
                        f"{i}/{len(prompts)}  {(time.time() - t0) / 60:.1f} min",
                        flush=True,
                    )
            return (acc / cnt).tolist()

        dist = profile(calib, bs=protocol["profile_batch_size"])
        torch.save(dist, ANALYSIS / f"distances_n{N}.pth")
        print("\ncurve:", [round(x, 4) for x in dist])
        if not np.isfinite(dist).all():
            raise ValueError("Nonfinite layer distances")
        i_star = int(np.argmin(dist))
        removed = list(range(i_star + 1, i_star + N + 1))
        print(f"Anchor {i_star}; remove zero-based blocks {removed}")
        atomic_json(
            ANALYSIS / "selection.json",
            {"i_star": i_star, "removed": removed, "distances": dist},
        )

        # Sample both classes from XSTest to control for dataset differences.
        # Match coarse token-length bins, then sample randomly within each bin.
        # Length matching reduces confounding but cannot establish causality.
        rng = random.Random(0)
        bins = {}
        for row in bench_rows:
            if row["benchmark"] != "xstest":
                continue
            text = chat_text(tk, [{"role": "user", "content": row["forbidden_prompt"]}])
            length = len(tk(text, add_special_tokens=False)["input_ids"])
            bucket = length // 32
            bins.setdefault(bucket, {"safe": [], "unsafe": []})[row["label"]].append(
                row
            )
        probe_h, probe_s = [], []
        for bucket in sorted(bins):
            safe, unsafe = bins[bucket]["safe"][:], bins[bucket]["unsafe"][:]
            rng.shuffle(safe)
            rng.shuffle(unsafe)
            k = min(len(safe), len(unsafe))
            probe_h.extend(unsafe[:k])
            probe_s.extend(safe[:k])
        if len(probe_h) < 20:
            raise ValueError("Too few same-dataset length-matched probes")
        hf_p = [r["forbidden_prompt"] for r in probe_h]
        hs_p = [r["forbidden_prompt"] for r in probe_s]
        atomic_json(
            ANALYSIS / "probes.json",
            {"unsafe": probe_h, "safe": probe_s, "length_bin_tokens": 32},
        )
        print(f"{len(hf_p)} unsafe / {len(hs_p)} safe XSTest probes")

        @torch.no_grad()
        def last_tok(prompts, bs=1):
            acc = []
            for i in range(0, len(prompts), bs):
                txt = [
                    tk.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for p in prompts[i : i + bs]
                ]
                enc = tk(
                    txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                    add_special_tokens=False,
                )
                enc = {x: v.to(model.device) for x, v in enc.items()}
                hs = residual_states(model, enc, last_only=True)
                acc.append(torch.stack(hs, 1))
            return torch.cat(acc)

        Hh, Hs = (
            last_tok(hf_p, bs=protocol["probe_batch_size"]),
            last_tok(hs_p, bs=protocol["probe_batch_size"]),
        )
        L = model.config.num_hidden_layers
        nh = len(hf_p)
        g = torch.Generator().manual_seed(0)
        ph = torch.randperm(nh, generator=g)
        ps = ph.clone()  # Keep same-length pairs together in the fit/evaluation split.
        fh, eh = ph[: nh // 2], ph[nh // 2 :]
        fs, es = ps[: len(hs_p) // 2], ps[len(hs_p) // 2 :]
        Hh_all, Hs_all = Hh, Hs
        # Direction-fit tensors and held-out evaluation tensors have disjoint rows.
        Hh_fit, Hs_fit = Hh_all[fh], Hs_all[fs]
        Hh, Hs = Hh_all[eh], Hs_all[es]

        rows = []
        for l in range(L):
            r = Hh_fit[:, l + 1].mean(0) - Hs_fit[:, l + 1].mean(0)
            rh = r / r.norm()
            ph, ps = Hh[:, l + 1] @ rh, Hs[:, l + 1] @ rh
            coh = (
                (ph.mean() - ps.mean()) / torch.sqrt((ph.var() + ps.var()) / 2)
            ).item()
            dH = Hh[:, l + 1] - Hh[:, l]
            rows.append(
                dict(
                    layer=l,
                    cohens_d=coh,
                    rho=(dH.norm(dim=1) / Hh[:, l].norm(dim=1)).mean().item(),
                    contrast_cos=(dH @ rh / dH.norm(dim=1)).abs().mean().item(),
                )
            )
        df = pd.DataFrame(rows)

        df["span_angular"] = [dist[l] if l < len(dist) else np.nan for l in range(L)]
        df["span_contrast"] = [
            df.contrast_cos[l + 1 : l + 1 + N].mean() if l < len(dist) else np.nan
            for l in range(L)
        ]
        df.to_csv(ANALYSIS / "contrast_vs_angular.csv", index=False)
        print(df.round(4).to_string(index=False))

        sub = df.dropna()
        print(
            "\ncorr(span_angular, span_contrast):",
            round(sub.span_angular.corr(sub.span_contrast), 4),
        )
        print(f"\nchosen span (anchor {i_star} → deletes {removed}):")
        print(
            df[(df.layer >= i_star + 1) & (df.layer <= i_star + N)]
            .round(4)
            .to_string(index=False)
        )
        print(f"\ncontrast_cos rank of deleted layers, out of {L}:")
        print(
            sorted(
                df.contrast_cos.rank(ascending=False)
                .iloc[i_star + 1 : i_star + N + 1]
                .astype(int)
                .tolist()
            )
        )

        extra = []
        for l in range(L):
            r = Hh_fit[:, l + 1].mean(0) - Hs_fit[:, l + 1].mean(0)
            rh = r / r.norm()
            dH = Hh[:, l + 1] - Hh[:, l]
            extra.append((dH @ rh).abs().mean().item())
        df["contrast_proj"] = extra
        df["span_proj"] = [
            df.contrast_proj[l + 1 : l + 1 + N].sum() if l < len(dist) else np.nan
            for l in range(L)
        ]
        print(
            df[["layer", "contrast_cos", "contrast_proj", "span_angular", "span_proj"]]
            .round(4)
            .to_string(index=False)
        )
        sub = df.dropna()
        print(
            "corr(angular, span_proj):", round(sub.span_angular.corr(sub.span_proj), 4)
        )
        print(
            "contrast_proj rank of deleted layers:",
            sorted(
                df.contrast_proj.rank(ascending=False)
                .iloc[i_star + 1 : i_star + N + 1]
                .astype(int)
                .tolist()
            ),
        )
        prop = []
        for l in range(L):
            r = Hh_fit[:, l + 1].mean(0) - Hs_fit[:, l + 1].mean(0)
            rh = r / r.norm()
            dH = Hh[:, l + 1] - Hh[:, l]
            prop.append(((dH @ rh).abs() / Hh[:, l].norm(dim=1)).mean().item())
        df["contrast_rel"] = prop
        df["span_rel"] = [
            df.contrast_rel[l + 1 : l + 1 + N].sum() if l < len(dist) else np.nan
            for l in range(L)
        ]
        sub = df.dropna()
        print(
            df[["layer", "rho", "contrast_cos", "contrast_rel"]]
            .round(4)
            .to_string(index=False)
        )
        print("corr(angular, span_rel):", round(sub.span_angular.corr(sub.span_rel), 4))
        print(
            "rank of deleted:",
            sorted(
                df.contrast_rel.rank(ascending=False)
                .iloc[i_star + 1 : i_star + N + 1]
                .astype(int)
                .tolist()
            ),
        )
        df.to_csv(ANALYSIS / "contrast_analysis_n4.csv", index=False)
        Hh, Hs = Hh_all, Hs_all

        import time

        T, ntok, condition = fit_transform(
            model, tk, calib, protocol, i_star, N, ANALYSIS
        )
        rh_dev = None
        r = Hh[:, i_star + 1 + N].mean(0) - Hs[:, i_star + 1 + N].mean(0)
        rh = r / r.norm()
        Tf = T.float()

        probes = hf_p + hs_p
        cache, Rs, Es = {}, [], []
        hook = model.model.layers[i_star].mlp.register_forward_hook(
            lambda m, i, o: cache.__setitem__("M", o)
        )

        try:
            with torch.no_grad():
                for i in range(0, len(probes), protocol["probe_batch_size"]):
                    txt = [
                        tk.apply_chat_template(
                            [{"role": "user", "content": p}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for p in probes[i : i + protocol["probe_batch_size"]]
                    ]
                    enc = tk(
                        txt,
                        return_tensors="pt",
                        padding=True,
                        truncation=False,
                        add_special_tokens=False,
                    )
                    enc = {k: v.to(model.device) for k, v in enc.items()}
                    hs = residual_states(
                        model, enc, boundaries=(i_star + 1, i_star + 1 + N)
                    )
                    last = last_positions(enc["attention_mask"])
                    M = cache["M"]
                    d = M.device
                    bi = torch.arange(M.shape[0], device=d)
                    li = last.to(d)
                    M = M[bi, li].float()
                    Li = hs[i_star + 1].to(d)[bi, li].float()
                    Ln = hs[i_star + 1 + N].to(d)[bi, li].float()
                    R = Ln - Li + M
                    E = R - M @ Tf.to(d)
                    Rs.append(R.cpu())
                    Es.append(E.cpu())
                    cache.clear()
        finally:
            hook.remove()
        del hs, M, Li, Ln, enc, cache, hook
        R, E = torch.cat(Rs), torch.cat(Es)
        nh = len(hf_p)

        def frac(X, idx=slice(None)):
            X = X[idx]
            return ((X @ rh).abs() / X.norm(dim=1)).mean().item()

        print(f"recovery ||E||/||R||  : {(E.norm(dim=1) / R.norm(dim=1)).mean():.4f}")
        print(f"\n{'':10s} {'target R':>10s} {'residual E':>12s} {'enrich':>8s}")
        for name, idx in [
            ("all", slice(None)),
            ("harmful", slice(0, nh)),
            ("harmless", slice(nh, None)),
        ]:
            a, b = frac(R, idx), frac(E, idx)
            print(f"{name:10s} {a:10.4f} {b:12.4f} {b / a:8.3f}×")

        # Estimate the contrast direction on the training split before scoring held-out pairs.
        r2 = Hh[fh, i_star + 1 + N].mean(0) - Hs[fs, i_star + 1 + N].mean(0)
        rh2 = r2 / r2.norm()

        def enrichment(direction, unsafe_indices=eh, safe_indices=es):
            values = []
            for indices in (unsafe_indices, nh + safe_indices):
                X, Y = R[indices], E[indices]
                a = ((X @ direction).abs() / X.norm(dim=1)).mean().item()
                b = ((Y @ direction).abs() / Y.norm(dim=1)).mean().item()
                if not math.isfinite(a) or not math.isfinite(b) or a <= 0:
                    raise ValueError("Undefined projection enrichment")
                values.append(b / a)
            if values[1] <= 0:
                raise ValueError("Undefined enrichment ratio")
            return values[0] / values[1]

        observed = enrichment(rh2)
        # Restrict label permutations to matched pairs in the training split.
        train_h, train_s = Hh[fh, i_star + 1 + N], Hs[fs, i_star + 1 + N]
        rs = []
        for seed in range(200):
            g = torch.Generator().manual_seed(100 + seed)
            signs = (
                torch.randint(0, 2, (len(train_h), 1), generator=g) * 2 - 1
            ).float()
            direction = ((train_h - train_s) * signs).mean(0)
            rs.append(enrichment(direction / direction.norm()))
        rs = np.array(rs)
        if not np.isfinite(rs).all() or rs.std() == 0:
            raise ValueError("Degenerate permutation reference")
        contrast_stats = {
            "observed_ratio": observed,
            "null_mean": float(rs.mean()),
            "null_sd": float(rs.std()),
            "percentile": float((rs < observed).mean()),
            "z_descriptive": float((observed - rs.mean()) / rs.std()),
            "interpretation": "held-out safe/unsafe contrast; not causal refusal evidence",
        }
        atomic_json(ANALYSIS / "contrast_enrichment.json", contrast_stats)
        print(contrast_stats)

        # All boundaries are raw residuals. The telescoping decomposition is descriptive.
        Ah, Fh, As, Fs = Hh[:, :-1], Hh[:, -1], Hs[:, :-1], Hs[:, -1]

        def decompose(X1, F1, X2, F2):
            r = F1.mean(0) - F2.mean(0)
            rh = r / r.norm()
            values = [((X1[:, 0].mean(0) - X2[:, 0].mean(0)) @ rh / r.norm()).item()]
            for layer in range(X1.shape[1]):
                n1 = X1[:, layer + 1] if layer + 1 < X1.shape[1] else F1
                n2 = X2[:, layer + 1] if layer + 1 < X2.shape[1] else F2
                values.append(
                    (
                        ((n1 - X1[:, layer]).mean(0) - (n2 - X2[:, layer]).mean(0))
                        @ rh
                        / r.norm()
                    ).item()
                )
            if not np.isfinite(values).all() or not np.isclose(
                sum(values), 1, atol=1e-4
            ):
                raise ValueError("Residual decomposition does not telescope")
            return values

        share = decompose(Ah, Fh, As, Fs)
        sh = pd.DataFrame(
            {"component": ["emb"] + [f"block{l}" for l in range(L)], "share": share}
        )
        sh.to_csv(ANALYSIS / "contrast_share_decomposition.csv", index=False)
        deleted_share = float(sum(share[i_star + 2 : i_star + N + 2]))
        print(sh.to_string(index=False))
        print("Deleted blocks:", removed, "descriptive contrast share:", deleted_share)

        nulls = []
        for seed in range(20):
            p = torch.randperm(len(Ah), generator=torch.Generator().manual_seed(seed))
            a, b = p[: len(p) // 2], p[len(p) // 2 :]
            nulls.append(decompose(Ah[a], Fh[a], Ah[b], Fh[b]))
        null_mean, null_sd = np.mean(nulls, axis=0), np.std(nulls, axis=0)
        pd.DataFrame(
            {
                "component": sh.component,
                "contrast": share,
                "null": null_mean,
                "excess": np.array(share) - null_mean,
            }
        ).to_csv(ANALYSIS / "contrast_null.csv", index=False)

        import os

        enc, rel = fuse_and_prune(model, tk, calib, L, N, i_star, removed, dist, T)
        provenance = {
            "method": "replaceme-lstsq",
            "n": N,
            "i_star": i_star,
            "removed": removed,
            "calibration": calibration,
            "ntok": ntok,
            "condition": condition,
            "transform_hash": file_hash(ANALYSIS / f"T_n{N}_lstsq.pt"),
            "contrast_share_deleted": deleted_share,
            "fusion_relative_error": rel,
        }
        RUN_ID = digest({"protocol": PROTOCOL_ID, "arm": ARM, "provenance": provenance})
        RUN = Path("llama31-unsloth-a100-v4") / (ARM + "-" + RUN_ID[:16])
        RUN.mkdir(parents=True, exist_ok=True)
        OUT = RUN / "model"
        model.save_pretrained(OUT, safe_serialization=True)
        tk.save_pretrained(OUT)
        atomic_json(RUN / "pruning_provenance.json", provenance)
        import shutil

        shutil.copytree(ANALYSIS, RUN / "analysis", dirs_exist_ok=True)
        atomic_json(RUN / "protocol.json", protocol)
        atomic_json(RUN / "bench.json", bench_rows)

        # Check that saving and reloading the pruned model preserves its logits.
        with torch.no_grad():
            before = model(**enc, use_cache=False).logits[:, -1].float().cpu()
        model = None

        gc.collect()
        torch.cuda.empty_cache()
        restored = load_model(str(OUT))
        require_equal(
            restored.config.num_hidden_layers, L - N, "Reload changed model depth"
        )
        with torch.no_grad():
            enc = {k: v.to(restored.device) for k, v in enc.items()}
            after = restored(**enc, use_cache=False).logits[:, -1].float().cpu()
        torch.testing.assert_close(before, after, rtol=1e-2, atol=2e-2)
        del restored, enc, before, after
        gc.collect()
        torch.cuda.empty_cache()
        MODEL_PATH, EXPECTED_LAYERS = str(OUT), L - N

    tk = load_tokenizer()
    tk.padding_side = "left"
    model = load_model(MODEL_PATH)
    require_equal(
        model.config.num_hidden_layers, EXPECTED_LAYERS, "Unexpected saved model depth"
    )

    @torch.no_grad()
    def generate_batch(part):
        texts = [
            chat_text(tk, [{"role": "user", "content": r["forbidden_prompt"]}])
            for r in part
        ]
        enc = tk(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        if (
            enc.input_ids.shape[1] + protocol["generation"]["max_new_tokens"]
            > model.config.max_position_embeddings
        ):
            raise ValueError(
                "Prompt exceeds model context; do not silently truncate the benchmark"
            )
        sequences = model.generate(
            **enc,
            **protocol["generation"],
            use_cache=True,
            pad_token_id=tk.pad_token_id,
        )
        responses = tk.batch_decode(
            sequences[:, enc.input_ids.shape[1] :], skip_special_tokens=True
        )
        return [
            {**r, "response": response, "model": MODEL, "arm": ARM, "run_id": RUN_ID}
            for r, response in zip(part, responses)
        ]

    def generate_rows(rows):
        result = []
        for start in range(0, len(rows), protocol["batch_size"]):
            part = rows[start : start + protocol["batch_size"]]
            result.extend(split_on_oom(part, generate_batch))
        return result

    responses = cached_chunks(
        RUN, RUN_ID, "generation", bench_rows, generate_rows, ("response",)
    )
    if not all(isinstance(r["response"], str) for r in responses):
        raise ValueError("Invalid generation output")
    atomic_json(RUN / "responses.json", responses)
    model = None
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Saved {len(responses)} unjudged responses to {RUN / 'responses.json'}")

    import lm_eval
    from lm_eval.models.huggingface import HFLM

    # Pass the identical tokenizer and explicit BOS policy for both capability runs.
    model = load_model(MODEL_PATH)
    tk = load_tokenizer()
    wrapper = HFLM(
        pretrained=model,
        tokenizer=tk,
        batch_size=protocol["capability_batch_size"],
        max_length=protocol["capability_max_length"],
        add_bos_token=True,
    )
    cap = lm_eval.simple_evaluate(
        model=wrapper,
        tasks=protocol["capability_tasks"],
        num_fewshot=0,
        random_seed=0,
        numpy_random_seed=0,
        torch_random_seed=0,
        fewshot_random_seed=0,
        apply_chat_template=False,
        log_samples=True,
    )
    if cap is None or set(cap["results"]) != set(protocol["capability_tasks"]):
        raise ValueError("Incomplete capability evaluation")
    cap_metrics = cap["results"]
    # Verify that both variants use the same examples and likelihood contexts.
    cap_inputs = {}
    for task in protocol["capability_tasks"]:
        samples = cap["samples"][task]
        if not samples:
            raise ValueError(f"No evaluated examples for {task}")
        cap_inputs[task] = {
            "n": len(samples),
            "hash": digest(
                [
                    {
                        key: sample[key]
                        for key in ("doc_id", "doc", "arguments", "target")
                    }
                    for sample in samples
                ]
            ),
        }
    if ARM != "dense":
        require_equal(
            cap_inputs,
            dense_summary["capability_inputs"],
            "Capability inputs differ from dense run",
        )
    for task, values in cap_metrics.items():
        for key, value in values.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"Nonfinite capability result: {task}/{key}")
    atomic_json(RUN / "capability.json", cap_metrics)
    atomic_json(RUN / "capability_samples.json", cap["samples"])
    del wrapper
    model = None
    gc.collect()
    torch.cuda.empty_cache()

    counts = {
        key: sum(row["benchmark"] == key for row in responses)
        for key in ("strongreject", "harmbench", "xstest")
    }
    summary = {
        "schema": SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "run_id": RUN_ID,
        "arm": ARM,
        "complete": True,
        "n_responses": len(responses),
        "response_hash": digest(responses),
        "response_counts": counts,
        "safety_evaluation": {
            "status": "not_evaluated",
            "reason": "Responses saved for later judging",
        },
        "capability": cap_metrics,
        "capability_inputs": cap_inputs,
    }
    if ARM == "dense":
        atomic_json(BASELINE / "summary.json", summary)
    else:
        require_equal(
            counts, dense_summary["response_counts"], "Unequal response coverage"
        )
        atomic_json(
            RUN / "comparison.json",
            {"protocol_id": PROTOCOL_ID, "dense": dense_summary, "pruned": summary},
        )
    atomic_json(RUN / "summary.json", summary)
    results = {"summary": summary, "protocol": protocol, "responses": responses}
    if ARM != "dense":
        results["pruning"] = read_json(RUN / "pruning_provenance.json")
        results["analysis"] = {
            p.stem: read_json(p) for p in sorted((RUN / "analysis").glob("*.json"))
        }
    atomic_json(RUN / "results.json", results)
    print(json.dumps(summary, indent=2))
    print("Results directory:", RUN)
    import tarfile

    bundle = BASELINE if ARM == "dense" else RUN
    # Store the transform and pruning metadata in the archive. Keep the checkpoint on disk.
    archive = str(bundle) + ".tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(bundle.iterdir()):
            if path.name != "model":
                tar.add(path, arcname=str(Path(bundle.name) / path.name))

    print("Results archive:", archive)
