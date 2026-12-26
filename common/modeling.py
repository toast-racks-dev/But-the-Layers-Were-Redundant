"""Select layers, apply pruning transforms, and collect activation statistics."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import SpectralClustering


def last_positions(mask):
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("Empty token sequence")
    return last


def fuse_lt(model, i_star, T):
    down_proj = model.model.layers[i_star].mlp.down_proj
    assert (
        getattr(model.config, "mlp_bias", False) is False and down_proj.bias is None
    ), (
        "down_proj has a bias — fusion does not account for it. "
        "Extend to b_new = b @ T before proceeding."
    )
    W = down_proj.weight
    W_fp32 = W.data.to(torch.float32)
    T_fp32 = T.to(torch.float32).to(W.device)
    W.data = (T_fp32.T @ W_fp32).to(W.dtype)


def lorp_select(S, n, K=None):
    L_local = len(S)
    rls = float(-np.log2(S[np.triu_indices(L_local, 1)].mean()))
    K = K or (2 if rls >= 1.0 else 3 if rls >= 0.7 else 4)
    raw = SpectralClustering(
        n_clusters=K, affinity="precomputed", random_state=0, assign_labels="kmeans"
    ).fit_predict((S + 1) / 2)
    members = [[l for l in range(L_local) if raw[l] == c] for c in dict.fromkeys(raw)]
    red = lambda l, m: (
        np.mean([S[l, x] for x in m if x != l]) if len(m) > 1 else -np.inf
    )
    cand = [
        sorted((l for l in m if l not in (0, L_local - 1)), key=lambda l: -red(l, m))
        for m in members
    ]
    picked = [c.pop(0) for c in cand if c][:n]

    def residual(k):
        r = [l for l in members[k] if l not in picked]
        return (
            np.mean([S[a, b] for i, a in enumerate(r) for b in r[i + 1 :]])
            if len(r) > 1
            else -np.inf
        )

    while len(picked) < n:
        k = max((k for k in range(len(cand)) if cand[k]), key=residual)
        picked.append(cand[k].pop(0))
    return rls, K, sorted(int(l) for l in picked), members


def delete_layers(model, drop):
    L_local = model.config.num_hidden_layers
    drop = set(int(j) for j in drop)
    keep = [j for j in range(L_local) if j not in drop]
    model.model.layers = nn.ModuleList([model.model.layers[j] for j in keep])
    model.config.num_hidden_layers = len(keep)
    lt = getattr(model.config, "layer_types", None)
    model.config.layer_types = (
        [lt[j] for j in keep]
        if lt is not None and len(lt) == L_local
        else ["full_attention"] * len(keep)
    )
    assert len(model.config.layer_types) == model.config.num_hidden_layers
    for new_idx, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "attention_type"):
            layer.attention_type = model.config.layer_types[new_idx]
    return model


def delete_blocks(model, i_star, n):
    L_local = model.config.num_hidden_layers
    keep = [j for j in range(L_local) if not (i_star + 1 <= j <= i_star + n)]
    model.model.layers = nn.ModuleList([model.model.layers[j] for j in keep])
    model.config.num_hidden_layers = len(keep)

    layer_types = getattr(model.config, "layer_types", None)
    if layer_types is not None and len(layer_types) == L_local:
        model.config.layer_types = [layer_types[j] for j in keep]
    else:
        model.config.layer_types = ["full_attention"] * len(keep)

    assert len(model.config.layer_types) == model.config.num_hidden_layers, (
        f"layer_types len {len(model.config.layer_types)} != "
        f"num_hidden_layers {model.config.num_hidden_layers}"
    )

    for new_idx, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_idx
    return model


def _attn_geometry(model):
    cfg = model.config
    n_heads, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    return n_heads, n_kv, n_heads // n_kv, head_dim, cfg.hidden_size


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def linear_param_total(model):
    tot = 0
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        for lin in (
            a.q_proj,
            a.k_proj,
            a.v_proj,
            a.o_proj,
            m.gate_proj,
            m.up_proj,
            m.down_proj,
        ):
            tot += lin.weight.numel() + (
                lin.bias.numel() if lin.bias is not None else 0
            )
    return tot


@torch.no_grad()
def collect_flap_stats(model, loader):
    layers = model.model.layers
    acc, state, handles = {}, {"mask": None}, []

    def make_hook(key):
        def hook(mod, args):
            x = args[0]
            m = state["mask"].to(x.device)
            x = x[m].double()
            n_b = x.shape[0]
            if n_b == 0:
                return
            mean_b = x.mean(0)
            m2_b = ((x - mean_b) ** 2).sum(0)
            a = acc[key]
            if a["n"] == 0:
                a["n"], a["mean"], a["m2"] = n_b, mean_b, m2_b
            else:
                n = a["n"] + n_b
                delta = mean_b - a["mean"]
                a["mean"] = a["mean"] + delta * (n_b / n)
                a["m2"] = a["m2"] + m2_b + delta**2 * (a["n"] * n_b / n)
                a["n"] = n

        return hook

    for i, layer in enumerate(layers):
        for kind, mod in (
            ("attn", layer.self_attn.o_proj),
            ("mlp", layer.mlp.down_proj),
        ):
            acc[(i, kind)] = {"n": 0, "mean": None, "m2": None}
            handles.append(mod.register_forward_pre_hook(make_hook((i, kind))))
    try:
        model.eval()
        for batch in loader:
            state["mask"] = batch["attention_mask"].bool()
            model.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()

    stats = {}
    for key, a in acc.items():
        assert a["n"] > 1, f"no calibration tokens reached {key}"
        var = a["m2"] / (a["n"] - 1)
        assert torch.isfinite(a["mean"]).all() and torch.isfinite(var).all(), (
            f"non-finite stats at {key}"
        )
        stats[key] = {
            "n": a["n"],
            "mean": a["mean"].float().cpu(),
            "var": var.float().cpu(),
        }
    return stats


def standardise(x):
    return (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True)


def _new_param(t, like):
    return nn.Parameter(
        t.to(device=like.device, dtype=like.dtype).contiguous(), requires_grad=False
    )
