
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#1f6fb4", "#e07b28"
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"


def label(r):
    if r.family == "zurich":
        return f"δ={r.delta:g}"
    return f"δ={r.delta:g}, λ={r.order:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="paper/figures/tpr_vs_ppl")
    args = ap.parse_args()

    df = pd.read_csv(Path(args.run_dir) / "summary.csv")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(4.2, 3.0))

    series = [
        ("zurich", "Zurich (token only)", BLUE, "o"),
        ("joint", "Joint (token + order)", ORANGE, "s"),
    ]
    default_off = {"zurich": (6, -11), "joint": (-6, 8)}
    point_off = {
        "δ=2": (-7, 4),
        "δ=1, λ=1": (6, -11),
        "δ=6": (-4, -12),
        "δ=4, λ=1": (0, 10),
    }
    for fam, name, color, marker in series:
        d = df[df.family == fam].sort_values("dlog_ppl")
        x, y = d.dlog_ppl.values, d["TPR@1%FPR"].values
        xerr = [x - d.dlog_lo.values, d.dlog_hi.values - x]
        yerr = [y - d.TPR_lo.values, d.TPR_hi.values - y]
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color,
                    elinewidth=0.8, alpha=0.45, capsize=0, zorder=2)
        ax.plot(x, y, color=color, lw=1.6, marker=marker, ms=5.5, mfc=color,
                mec="white", mew=1.2, zorder=3, label=name)
        for _, r in d.iterrows():
            lab = label(r)
            dx, dy = point_off.get(lab, default_off[fam])
            ax.annotate(lab, (r.dlog_ppl, r["TPR@1%FPR"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7, color=MUTED,
                        ha="left" if dx > 0 else ("right" if dx < 0 else "center"),
                        va="center")

    ax.set_xlabel(r"$\Delta\log\mathrm{PPL}$ vs. unwatermarked  (lower is better)")
    ax.set_ylabel("TPR @ 1% FPR")
    ax.set_xlim(0, df.dlog_hi.max() * 1.04)
    ax.set_ylim(0, 1.03)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=8, handlelength=2.0)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print(f"wrote {out}.pdf / .png")


if __name__ == "__main__":
    main()
