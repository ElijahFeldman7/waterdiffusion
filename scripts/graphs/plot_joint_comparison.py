import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "runs/joint_cmp_T0.0_3313500/summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/figures/joint_comparison.pdf")
    args = parser.parse_args()
    with args.summary.open(newline="") as source:
        rows = list(csv.DictReader(source))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.6, 4.1), layout="constrained")
    series = [
        ("Joint (ours)", "#4878CF", "o", [r for r in rows if r["family"] == "joint"]),
        ("Zurich (token only)", "#F08043", "s", [r for r in rows if r["family"] == "zurich"]),
        ("Order only (ours)", "#49986A", "^", [r for r in rows if r["family"] == "order"]),
        ("DGMark", "#9467BD", "D", [r for r in rows if r["family"] == "dgmark"]),
    ]
    for label, color, marker, group in series:
        group.sort(key=lambda r: float(r["log_ppl"]))
        x = [float(r["log_ppl"]) for r in group]
        y = [float(r["TPR@1%FPR"]) for r in group]
        lo = [float(r["TPR_lo"]) for r in group]
        hi = [float(r["TPR_hi"]) for r in group]
        ax.plot(x, y, color=color, marker=marker, markersize=5.8,
                markeredgecolor="white", markeredgewidth=0.7, linewidth=1.8,
                label=label, zorder=3)
        if len(group) > 1:
            ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0)
        else:
            ax.errorbar(x, y, yerr=[[y[0] - lo[0]], [hi[0] - y[0]]],
                        color=color, fmt="none", capsize=3, linewidth=1.2)

    null = next(r for r in rows if r["family"] == "none")
    ax.axvline(float(null["log_ppl"]), color="#E53935", linestyle="--",
               linewidth=1.4, label="Unwatermarked model")
    ax.set_xlabel(r"$\leftarrow$ log(Perplexity)")
    ax.set_ylabel(r"TPR @ 1% FPR $\rightarrow$")
    ax.set_ylim(-0.025, 1.045)
    ax.set_xlim(0.855, 1.22)
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.set_axisbelow(True)
    ax.grid(color="#D5D5D5", linestyle=":", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.7, color="#777777")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
