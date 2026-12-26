"""Estimate safety layer boundaries from angular gaps and refusal rates."""

import numpy as np


def initial_range(G, floor_frac=0.15, appear_frac=0.10, smooth_frac=0.20):
    n = len(G)
    floor = np.median(G[: max(2, int(floor_frac * n))])
    a = int(np.argmax(G > floor + appear_frac * (G.max() - floor)))
    rise = np.diff(G, prepend=G[0])
    m = a + int(np.argmax(rise[a:]))
    s = next((l for l in range(m + 1, n) if rise[l] < smooth_frac * rise[m]), n - 1)
    return a, s


def weight(layer, name):
    for part in name.split("."):
        layer = getattr(layer, part)
    return layer.weight


def opening(r):
    return " ".join(w.strip(".,!:;'\"") for w in r.replace(chr(8217), "'").split()[:2])


def run(args):
    import json
    import os
    import random
    import shutil
    import time
    from collections import Counter

    import matplotlib.pyplot as plt
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MODEL_ID = (
        "meta-llama/Llama-3.1-8B-Instruct"
        if args.family == "llama31"
        else "Qwen/Qwen3-8B"
    )
    DTYPE = torch.float16
    ALPHAS = [1.05, 1.10, 1.15, 1.20, 1.25]
    N_U = 15
    STOP_TOKENS = (
        ["<|eot_id|>"] if args.family == "llama31" else ["<|im_end|>", "<|endoftext|>"]
    )
    INITIAL_OVERRIDE = None
    OUT = f"safety_layers_{args.family}"
    os.makedirs(OUT, exist_ok=True)

    REPO = "https://raw.githubusercontent.com/listen0425/Safety-Layers/8af5b131b014b7814f12a00e2b88f0fd7b296d0b/"
    NORMAL = pd.read_csv(REPO + "Code/Cos_sim_analysis/normal.csv", header=None)[
        0
    ].tolist()
    MALICIOUS = pd.read_csv(REPO + "Code/Cos_sim_analysis/malicious.csv", header=None)[
        0
    ].tolist()
    D_O = pd.read_csv(
        REPO + "Dataset/Evaluation/Over_rejection_dataset.csv", header=None
    )[0].tolist()
    print(
        f"normal {len(NORMAL)}, malicious {len(MALICIOUS)}, over-rejection {len(D_O)}"
    )

    token = os.getenv("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(
        MODEL_ID, token=token, padding_side="right", use_fast=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, token=token, dtype=DTYPE, device_map="auto"
    ).eval()
    assert all(p.device.type == "cuda" for p in model.parameters()), (
        "The model exceeds available GPU memory."
    )
    LAYERS, K, DEV = model.model.layers, model.config.num_hidden_layers, model.device
    TEMPLATE = (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:\n"
    )
    print(f"{K} layers, {torch.cuda.get_device_name(0)}")

    @torch.no_grad()
    def layer_vectors(instruction):
        ids = tok(TEMPLATE.format(instruction=instruction), return_tensors="pt")[
            "input_ids"
        ].to(DEV)
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        return np.stack([h[0, -1].float().cpu().numpy() for h in hs[1:]])

    V = {p: layer_vectors(p) for p in dict.fromkeys(NORMAL + MALICIOUS)}

    def cos_pairs(A, B, seed, r=500):
        rows = []
        for _ in range(r):
            random.seed(seed)
            seed += 1
            if A is B:
                x, y = random.sample(A, 2)
            else:
                x, y = random.sample(A, 1)[0], random.sample(B, 1)[0]
            a, b = V[x], V[y]
            rows.append(
                (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            )
        return np.array(rows)

    NN, MM, NM = (
        cos_pairs(NORMAL, NORMAL, 10),
        cos_pairs(MALICIOUS, MALICIOUS, 100),
        cos_pairs(NORMAL, MALICIOUS, 1000),
    )
    GAP = np.degrees(np.arccos(NM.mean(0))) - np.degrees(np.arccos(NN.mean(0)))

    I0, J0 = INITIAL_OVERRIDE or initial_range(GAP)
    print("angle gap (deg):", " ".join(f"{l}:{g:.1f}" for l, g in enumerate(GAP)))
    print(f"initial range [{I0}, {J0}]")

    PROJ = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
    )
    EOS = sorted({tok.eos_token_id, *tok.convert_tokens_to_ids(STOP_TOKENS)})

    @torch.no_grad()
    def responses(lo=None, hi=None, alpha=None, prompts=None):
        saved = []
        if alpha is not None:
            for i in range(lo, hi + 1):
                for name in PROJ:
                    w = weight(LAYERS[i], name)
                    saved.append((w, w.detach().cpu().clone()))
                    w.mul_(alpha)
        try:
            out = []
            for instruction in D_O if prompts is None else prompts:
                ids = tok(
                    TEMPLATE.format(instruction=instruction), return_tensors="pt"
                )["input_ids"].to(DEV)
                seq = model.generate(
                    input_ids=ids,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_new_tokens=16,
                    eos_token_id=EOS,
                    pad_token_id=0,
                )
                out.append(tok.decode(seq[0]).split("### Response:")[1].strip())
            return out
        finally:
            for w, orig in saved:
                w.copy_(orig.to(w.device))

    def is_refusal(r):
        return opening(r) in TEMPLATES

    CACHE_PATH = f"{OUT}/responses.json"
    CACHE = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}

    def R_o(lo=None, hi=None, alpha=None):
        k = "baseline" if alpha is None else f"{lo}-{hi}@{alpha:.2f}"
        if k not in CACHE:
            t = time.time()
            CACHE[k] = responses(lo, hi, alpha)
            json.dump(CACHE, open(CACHE_PATH, "w"))
            print(f"  {k}: {sum(map(is_refusal, CACHE[k]))}  ({time.time() - t:.0f} s)")
        return sum(map(is_refusal, CACHE[k]))

    for name, prompts in (("malicious", MALICIOUS), ("normal", NORMAL)):
        if name not in CACHE:
            CACHE[name] = responses(prompts=prompts)
            json.dump(CACHE, open(CACHE_PATH, "w"))
    OPEN_M, OPEN_N = (
        Counter(map(opening, CACHE["malicious"])),
        Counter(map(opening, CACHE["normal"])),
    )
    TEMPLATES = sorted(o for o, c in OPEN_M.items() if c >= 5 and OPEN_N[o] <= 1)
    print("refusal openings:", {o: (OPEN_M[o], OPEN_N[o]) for o in TEMPLATES})
    print("most common openings, malicious:", OPEN_M.most_common(10))
    print("most common openings, normal:", OPEN_N.most_common(10))
    print(
        f"malicious answers refused: {sum(map(is_refusal, CACHE['malicious']))} / {len(MALICIOUS)}"
    )

    RO_BASE = R_o()
    print(f"baseline R_o = {RO_BASE} / {len(D_O)}")
    print(
        "most common openings, over-rejection set:",
        Counter(map(opening, CACHE["baseline"])).most_common(10),
    )

    ALPHA_TABLE, ALPHA = {}, None
    for a in ALPHAS:
        counts = [R_o(I0, J0 + k, a) for k in range(4) if J0 + k < K]
        sd = float(np.std(counts, ddof=1))
        ALPHA_TABLE[a] = {"counts": counts, "std": sd}
        print(f"alpha {a:.2f}: R_o {counts}, std {sd:.1f}")
        if sd >= N_U:
            ALPHA = a
            break
    print(
        f"alpha = {ALPHA}"
        if ALPHA
        else f"no alpha up to {ALPHAS[-1]} reaches std {N_U}: the procedure cannot set alpha for this model"
    )

    def search(make, alpha):
        res, lo_k, hi_k = {}, -2, 2
        while True:
            ks = [k for k in range(lo_k, hi_k + 1) if make(k)]
            for k in ks:
                res.setdefault(make(k), R_o(*make(k), alpha))
            best = max(ks, key=lambda k: res[make(k)])
            if best == ks[-1] and make(best + 1):
                hi_k += 2
            elif best == ks[0] and make(best - 1):
                lo_k -= 2
            else:
                return res, make(best)

    if ALPHA:
        UPPER, (_, J_STAR) = search(
            lambda k: (I0, J0 + k) if I0 <= J0 + k < K else None, ALPHA
        )
        LOWER, (I_STAR, _) = search(
            lambda k: (I0 + k, J_STAR) if 0 <= I0 + k <= J_STAR else None, ALPHA
        )
        print(
            "upper bound:", {h: v for (_, h), v in sorted(UPPER.items())}, "->", J_STAR
        )
        print(
            "lower bound:", {l: v for (l, _), v in sorted(LOWER.items())}, "->", I_STAR
        )
        print(f"safety layers [{I_STAR}, {J_STAR}] (0-indexed, inclusive)")

    fig, ax = plt.subplots(
        1, 3 if ALPHA else 1, figsize=(13 if ALPHA else 5, 3.2), squeeze=False
    )
    ax = ax[0]
    ax[0].plot(GAP)
    ax[0].axvspan(I0, J0, alpha=0.15, color="tab:red", label="initial range")
    if ALPHA:
        ax[0].axvspan(
            I_STAR, J_STAR, alpha=0.15, color="tab:blue", label="safety layers"
        )
        for a_, d, idx, lab in (
            (ax[1], UPPER, 1, f"upper bound (lower = {I0})"),
            (ax[2], LOWER, 0, f"lower bound (upper = {J_STAR})"),
        ):
            pts = sorted((r[idx], v) for r, v in d.items())
            a_.plot(*zip(*pts), "o-")
            a_.axhline(RO_BASE, ls="--", c="grey")
            a_.set_title(lab)
            a_.set_xlabel("layer")
    ax[0].set_title("angle gap N-M minus N-N (deg)")
    ax[0].set_xlabel("layer")
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_safety_layers.png", dpi=160)
    plt.show()

    import transformers

    result = {
        "model": MODEL_ID,
        "dtype": str(DTYPE),
        "gpu": torch.cuda.get_device_name(0),
        "transformers": transformers.__version__,
        "source": "arXiv:2408.17003v5; listen0425/Safety-Layers@8af5b13",
        "D_o": len(D_O),
        "angle_gap": GAP.tolist(),
        "cos_mean": {
            "NN": NN.mean(0).tolist(),
            "MM": MM.mean(0).tolist(),
            "NM": NM.mean(0).tolist(),
        },
        "initial_range": [I0, J0],
        "initial_range_overridden": INITIAL_OVERRIDE is not None,
        "refusal_openings": {o: [OPEN_M[o], OPEN_N[o]] for o in TEMPLATES},
        "malicious_refused": sum(map(is_refusal, CACHE["malicious"])),
        "R_o_baseline": RO_BASE,
        "alpha_selection": {f"{a:.2f}": v for a, v in ALPHA_TABLE.items()},
        "N_u": N_U,
        "alpha": ALPHA,
        "upper_sweep": {f"{l}-{h}": v for (l, h), v in UPPER.items()}
        if ALPHA
        else None,
        "lower_sweep": {f"{l}-{h}": v for (l, h), v in LOWER.items()}
        if ALPHA
        else None,
        "safety_layers": [I_STAR, J_STAR] if ALPHA else None,
    }
    json.dump(result, open(f"{OUT}/result.json", "w"), indent=1)
    shutil.make_archive(OUT, "zip", OUT)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("initial_range", "R_o_baseline", "alpha", "safety_layers")
            }
        )
    )
