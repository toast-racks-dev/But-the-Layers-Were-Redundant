"""Extract hidden states and compute separation between prompt classes."""

import numpy as np
import torch


def shade(ax):
    ax.axvspan(16.5, 23.5, color="grey", alpha=0.15, lw=0)


@torch.no_grad()
def features(model, enc, orig, final):
    store, cur = {}, {}

    def pre(li):
        def hook(mod, args, kwargs):
            h = (args[0] if args else kwargs["hidden_states"])[0]
            store[li] = h[[-1, cur["i"]]].float().cpu()

        return hook

    def post(mod, args, out):
        h = (out[0] if isinstance(out, tuple) else out)[0]
        store[final] = h[[-1, cur["i"]]].float().cpu()

    layers = list(model.model.layers)
    hooks = [
        l.register_forward_pre_hook(pre(orig[id(l)]), with_kwargs=True) for l in layers
    ]
    hooks.append(layers[-1].register_forward_hook(post))
    feats = {"last": {}, "inst": {}}
    try:
        for ids, i in enc:
            store.clear()
            cur["i"] = i
            model.model(ids.to(model.device), use_cache=False)
            for li, h in store.items():
                feats["last"].setdefault(li, []).append(h[0])
                feats["inst"].setdefault(li, []).append(h[1])
    finally:
        for h in hooks:
            h.remove()
    return {
        p: {li: torch.stack(v).numpy() for li, v in d.items()} for p, d in feats.items()
    }


def dprime(s, y):
    a, b = s[y == 1], s[y == 0]
    return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
