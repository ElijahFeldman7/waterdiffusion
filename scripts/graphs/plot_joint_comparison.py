"""Plot measured detection/quality frontiers and inference trade-offs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[2]


def frontier(rows, x, y):
    """Keep configurations that improve detection at increasing cost."""
    best = -1.0
    selected = []
    for row in sorted(rows, key=lambda r: (float(r[x]), -float(r[y]))):
        if float(row[y]) > best:
            selected.append(row)
            best = float(row[y])
    return selected


def plot_series(ax, series, x, y, lower, upper, intervals=True):
    for label, color, marker, style, group in series:
        if not group:
            continue
        xs = [float(r[x]) for r in group]
        ys = [float(r[y]) for r in group]
        ax.plot(xs, ys, color=color, marker=marker, markersize=5.2,
                markeredgecolor="white", markeredgewidth=0.7, linewidth=1.9,
                linestyle=style, label=label, zorder=3)
        if intervals:
            lo = [max(0, v - float(r[lower])) for v, r in zip(ys, group)]
            hi = [max(0, float(r[upper]) - v) for v, r in zip(ys, group)]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, alpha=0.42,
                        fmt="none", capsize=2, linewidth=0.9, zorder=2)


def style_axis(ax, null_x):
    ax.axvline(null_x, color="#777777", linestyle=":", linewidth=1.1, zorder=1,
               label="Unwatermarked")
    ax.set_ylim(0, 1.035)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D6D6D6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.7, color="#777777")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "runs/followup/quality/dev/T0.5/summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "scripts/graphs/outputs/joint_comparison.pdf")
    parser.add_argument("--x", choices=["log_ppl", "dlog_ppl", "gen_time_s"], default="dlog_ppl")
    args = parser.parse_args()
    with args.summary.open(newline="") as source:
        rows = list(csv.DictReader(source))
    followup = "tpr" in rows[0]
    y, lower, upper = ("tpr", "tpr_lo", "tpr_hi") if followup else ("TPR@1%FPR", "TPR_lo", "TPR_hi")
    x = args.x
    timed = x == "gen_time_s"
    null = next(r for r in rows if r["family"] == "none")
    null_x = float(null[x])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "axes.labelsize": 11, "axes.edgecolor": "#666666",
                         "axes.linewidth": 0.8, "pdf.fonttype": 42})
    zurich = [r for r in rows if r["family"] == "zurich"]
    series = [
        ("Joint (ours)", "#3268B2", "o", "-", [r for r in rows if r["family"] == "joint"]),
        ("Token-only (confidence)", "#E28142", "s", "-", [r for r in zurich if r.get("remasking") != "random"]),
        ("Zurich (random remasking)", "#AA8249", "v", "--", [r for r in zurich if r.get("remasking") == "random"]),
        ("Order-only (ours)", "#438B63", "^", "-", [r for r in rows if r["family"] == "order"]),
        ("dgMARK", "#805AB0", "D", "-", [r for r in rows if r["family"] == "dgmark"]),
    ]
    measured = []
    for label, color, marker, style, group in series:
        if not group:
            continue
        if timed and group[0]["family"] == "dgmark":
            budgets = sorted({int(r.get("beam", 1)) for r in group})
            selected = [max((r for r in group if int(r.get("beam", 1)) == b), key=lambda r: float(r[y])) for b in budgets]
        elif timed:
            selected = [max(group, key=lambda r: float(r[y]))]
        else:
            selected = frontier(group, x, y)
        measured.append((label, color, marker, style, selected))

    # A focused panel resolves the near-origin quality comparisons. The full
    # sweep retains the published random-remasking baseline at its actual cost.
    comparable = [float(r[x]) for _, _, _, _, group in measured for r in group
                  if r.get("remasking") != "random"]
    full = [float(r[x]) for _, _, _, _, group in measured for r in group]
    focus = followup and not timed and max(full) - null_x > 1.35 * (max(comparable) - null_x)
    if focus:
        fig, (ax, overview) = plt.subplots(1, 2, figsize=(8.7, 4.5), sharey=True,
                                           gridspec_kw={"width_ratios": [2.4, 1]})
        plot_series(overview, measured, x, y, lower, upper, intervals=False)
        style_axis(overview, null_x)
        overview.set_title("Full sweep", fontsize=10)
        overview.tick_params(labelleft=False)
        ax.set_title("Comparable quality range", fontsize=10)
        span = max(comparable) - min(null_x, min(comparable))
        ax.set_xlim(min(null_x, min(comparable)) - .025 * span, max(comparable) + .045 * span)
        fig.subplots_adjust(left=.10, right=.98, top=.89, bottom=.23, wspace=.12)
    else:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        fig.subplots_adjust(left=.12, right=.98, top=.90, bottom=.23)
    plot_series(ax, measured, x, y, lower, upper)
    style_axis(ax, null_x)
    ax.set_ylabel("TPR at 1% calibrated FPR")
    if timed and followup:
        dg = next(group for label, _, _, _, group in measured if label == "dgMARK")
        best_joint = next(group[0] for label, _, _, _, group in measured if label == "Joint (ours)")
        best_dg = max(dg, key=lambda r: float(r[y]))
        for row in dg:
            ax.annotate(f"{row['beam']} beam" + ("s" if int(row["beam"]) != 1 else ""),
                        (float(row[x]), float(row[y])), xytext=(0, -15), textcoords="offset points",
                        ha="center", fontsize=8, color="#805AB0")
        if (abs(float(best_joint[y]) - float(best_dg[y])) <= 0.01 and
                abs(float(best_joint["dlog_ppl"]) - float(best_dg["dlog_ppl"])) <= 0.025):
            left, right = float(best_joint[x]), float(best_dg[x])
            ax.set_ylim(0, 1.105)
            ax.annotate("", (right, 1.035), (left, 1.035),
                        arrowprops={"arrowstyle": "<->", "color": "#3268B2", "linewidth": 1.2})
            ax.text((left + right) / 2, 1.048, f"{right / left:.1f}× faster at matched quality",
                    fontsize=9, color="#3268B2", ha="center", va="bottom")
    xlabel = {"log_ppl": "Log perplexity", "dlog_ppl": r"$\Delta$ log perplexity", "gen_time_s": "Inference time (s)"}[x]
    fig.supxlabel(xlabel, y=.13, fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
               ncols=3, frameon=False, fontsize=9, columnspacing=1.25, handlelength=2)
    if followup:
        temperature = float(null["temperature"])
        setting = "Greedy" if temperature == 0 else f"T = {temperature:g}"
        detail = "Highest TPR per method and beam size" if timed else "Measured Pareto frontiers"
        fig.suptitle(f"Development · {setting} · {detail}", fontsize=11, y=.985)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
