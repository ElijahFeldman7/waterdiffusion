"""Appendix figure: full development sweeps behind Figure 2.

Top row: nondominated frontier of every method over the whole quality range.
Bottom row: the low-cost region enlarged, with every configuration shown. JOLT is drawn
as one line per order strength lambda, with delta increasing along each line.
"""
from paper_style import *

ZOOM = (-.012, .40)
LAMBDA_COLORS = {0.5: "#f0b47a", 1.0: ORANGE, 2.0: "#8a4410"}
TEMPS = [("T0", "Greedy"), ("T0.5", "$T=0.5$")]


def frontier(group):
    group = group.sort_values("dlog_ppl")
    return group[group.tpr > group.tpr.cummax().shift(fill_value=-1)]


def by_delta(group):
    return group.sort_values("delta")


# Label offsets (points) that lead each dgMARK label into empty space in that panel.
LABEL_OFFSETS = {"T0": {1: (9, -3), 3: (26, -34), 5: (34, -20)},
                 "T0.5": {1: (9, -3), 3: (9, -10), 5: (9, 2)}}


def dgmark(ax, df, offsets=None):
    dg = df[df.family == "dgmark"].sort_values("beam")
    ax.scatter(dg.dlog_ppl, 100*dg.tpr, marker="^", color=PURPLE, s=30, zorder=6,
               label=None if offsets else "dgMARK")
    if offsets:
        for row in dg.itertuples():
            ax.annotate("Base" if row.beam == 1 else f"{row.beam}-beam",
                        (row.dlog_ppl, 100*row.tpr), xytext=offsets[row.beam],
                        textcoords="offset points", fontsize=6.5, color=PURPLE, va="center",
                        arrowprops=dict(arrowstyle="-", color=PURPLE, lw=.5, shrinkA=0, shrinkB=2))


def style(ax, title, xlim):
    ax.axvline(0, color=".65", lw=.7, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 103)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(color=".93", lw=.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(r"$\Delta \log(\mathrm{PPL})$")


def main():
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2), layout="constrained")
    letters = iter("abcd")
    for col, (temp, name) in enumerate(TEMPS):
        df = pd.read_csv(QUALITY/temp/"summary.csv")
        token = df[(df.family == "zurich") & (df.remasking == "low_confidence")]
        random = df[(df.family == "zurich") & (df.remasking == "random")]
        joint = df[df.family == "joint"]

        ax = axes[0, col]
        ax.axvspan(*ZOOM, color=".965", zorder=0, lw=0)
        for group, color, marker, ls, label in [(token, BLUE, "o", "-", "Token-only (confidence)"),
                                                (joint, ORANGE, "D", "-", "JOLT"),
                                                (random, GRAY, "s", "--", "DLM-KGW (random)")]:
            f = frontier(group)
            ax.plot(f.dlog_ppl, 100*f.tpr, color=color, marker=marker, ls=ls, lw=1.1, ms=3.8, label=label)
        dgmark(ax, df)
        style(ax, f"({next(letters)}) {name}: frontier of each method", (-.025, .94))
        ax.text(ZOOM[1] - .01, 3, "enlarged below", ha="right", va="bottom", fontsize=6, color=".45")

        ax = axes[1, col]
        g = by_delta(token)
        ax.plot(g.dlog_ppl, 100*g.tpr, color=BLUE, marker="o", lw=1, ms=3.8)
        for lam, color in LAMBDA_COLORS.items():
            g = by_delta(joint[joint.order == lam])
            ax.plot(g.dlog_ppl, 100*g.tpr, color=color, marker="D", lw=1.1, ms=3.8,
                    label=f"JOLT $\\lambda={lam:g}$")
        dgmark(ax, df, LABEL_OFFSETS[temp])
        style(ax, f"({next(letters)}) {name}: every configuration", ZOOM)
        ax.legend(loc="lower right", frameon=True, framealpha=.95, edgecolor="none", fontsize=6.5)

    # Panel letters run across rows: (a) (b) on top, (c) (d) below.
    for ax, letter in zip(axes.flat, "abcd"):
        ax.set_title("(" + letter + ")" + ax.get_title().split(")", 1)[1], fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("TPR at 1% FPR (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    save(fig, "strength_sweeps")


if __name__ == "__main__":
    main()
