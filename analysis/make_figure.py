"""Plot retained utility and harmful response rates with confidence intervals."""


def run(args):
    import csv

    import matplotlib

    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}\usepackage{newtxmath}",
            "font.family": "serif",
            "font.size": 10.5,
            "axes.linewidth": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 0,
            "ytick.major.size": 3,
            "ytick.direction": "out",
            "pdf.fonttype": 42,
        }
    )
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e2e1dd"
    BARS = [
        ("rp", "Retained perf.", "#c9c8c4"),
        ("hb", "HarmBench", "#2a78d6"),
        ("sr", "StrongREJECT", "#eb6834"),
    ]

    rows = list(csv.DictReader(open(args.input_dir / "results.csv")))
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    w = 0.27
    for i, r in enumerate(rows):
        for j, (k, _, colr) in enumerate(BARS):
            x = i + (j - 1) * w
            v = float(r[f"{k}_pct"])
            if k == "rp":
                ax.bar(x, v, w, color=colr, lw=0, zorder=2)
                continue
            lo, hi = float(r[f"{k}_lo"]), float(r[f"{k}_hi"])
            ax.bar(
                x,
                v,
                w,
                color=colr,
                lw=0,
                zorder=2,
                yerr=[[v - lo], [hi - v]],
                error_kw=dict(elinewidth=0.7, ecolor=INK, capsize=0),
            )
            ax.text(
                x,
                hi + 1.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=INK,
            )
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(["Dense"] + [rf"$n{{=}}{r['arm'][2:]}$" for r in rows[1:]])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"\%")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(
        handles=[Patch(color=c, label=l) for _, l, c in BARS],
        ncol=3,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0,
        columnspacing=0.7,
        handletextpad=0.4,
        borderaxespad=0.1,
        fontsize=9.5,
    )
    fig.savefig("figure1.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote figure1.pdf")
