"""Plot angular gaps, the safety layer interval, and the selected pruning spans."""


def run(args):
    import csv
    import json
    import os

    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    BAND = (17, 23)
    CUTS = [("$n{=}2$", 30, 31), ("$n{=}4$", 15, 18), ("$n{=}9$", 9, 17)]
    PREVIEW = args.preview

    def load():
        if os.path.exists(args.input_dir / "angular_gap.json"):
            d = json.load(open(args.input_dir / "angular_gap.json"))
            if isinstance(d, dict) and "G" in d:
                d = d["G"]
            elif isinstance(d, dict) and "angle_gap" in d:
                d = d["angle_gap"]
            if isinstance(d, dict):
                items = sorted((int(k), float(v)) for k, v in d.items())
                return [k for k, _ in items], [v for _, v in items]
            return list(range(len(d))), [float(v) for v in d]
        rows = list(csv.DictReader(open(args.input_dir / "angle_gap.csv")))
        return [int(r["layer"]) for r in rows], [float(r["angle_gap"]) for r in rows]

    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{newtxmath}",
            "font.family": "serif",
            "font.size": 10,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
        }
    )
    INK, MUTED, GRID, BANDC, BAR = "#0b0b0b", "#52514e", "#e2e1dd", "#e9e8e4", "#3a3936"

    L, gap = load()
    fig, (a, c) = plt.subplots(
        2,
        1,
        figsize=(3.35, 2.75),
        sharex=True,
        gridspec_kw={"height_ratios": [1.6, 0.62], "hspace": 0.12},
    )
    for ax in (a, c):
        ax.axvspan(BAND[0] - 0.5, BAND[1] + 0.5, color=BANDC, lw=0, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    a.plot(L, gap, color=INK, lw=1.4, zorder=3)
    a.set_ylabel(r"Angle gap ($^\circ$)")
    a.set_ylim(bottom=0)
    a.tick_params(axis="x", length=0)
    a.text(
        (BAND[0] + BAND[1]) / 2,
        1.01,
        r"safety associated layers $\{17,\dots,23\}$",
        transform=a.get_xaxis_transform(),
        ha="center",
        va="bottom",
        color=MUTED,
        fontsize=9.5,
    )

    for i, (lab, s, e) in enumerate(CUTS):
        y = len(CUTS) - 1 - i
        c.barh(y, e - s + 1, left=s - 0.5, height=0.55, color=BAR, lw=0, zorder=3)
    c.set_yticks(range(len(CUTS)))
    c.set_yticklabels([x[0] for x in CUTS][::-1])
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    c.set_ylim(-0.6, len(CUTS) - 0.4)
    c.set_xlabel("Layer")
    c.set_xlim(min(L) - 0.8, max(L) + 0.8)
    c.set_xticks([0, 10, 17, 23, 30])

    if PREVIEW:
        fig.text(
            0.5,
            0.55,
            "Preview based on traced values",
            ha="center",
            va="center",
            rotation=22,
            fontsize=15,
            color="#d6453d",
            alpha=0.4,
        )
    fig.savefig("safety_layers.pdf", bbox_inches="tight", pad_inches=0.02)
    if PREVIEW:
        open("safety_layers.PREVIEW", "w").write(
            "Preview generated from traced values. Exclude from quantitative analysis.\n"
        )
    elif os.path.exists("safety_layers.PREVIEW"):
        os.remove("safety_layers.PREVIEW")
    print("wrote safety_layers.pdf", "(PREVIEW)" if PREVIEW else "")
