from paper_style import *

JOLT, TOKEN = "joint:delta=2,order=1", "zurich:delta=2"
# Greedy decoding is set apart from the sampled temperatures by a gap and a divider,
# and is never joined to them by a line.
X = np.array([0, 1.6, 2.6, 3.6])
LABELS = ["Greedy", "0.3", "0.5", "0.7"]


def axis(ax, title, ylabel):
    ax.axvline(.8, color=".85", lw=.7, zorder=0)
    ax.set_xticks(X, LABELS)
    ax.set_xlim(-.5, 4.1)
    ax.set_xlabel("Sampling temperature $T$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)
    ax.grid(axis="y", color=".93", lw=.6)
    ax.set_axisbelow(True)


def series(ax, y, lo=None, hi=None, color=ORANGE, marker="D", label=None):
    if lo is not None:
        ax.errorbar(X, y, yerr=np.vstack([y - lo, hi - y]), fmt="none", ecolor=color,
                    elinewidth=.8, capsize=2.5, alpha=.8)
    ax.plot(X[1:], y[1:], color=color, lw=1.2)
    ax.plot(X, y, ls="none", marker=marker, color=color, ms=4.5, label=label, zorder=3)


if __name__ == "__main__":
    df = pd.read_csv(RUN/"temperature/summary.csv")
    paired = pd.read_csv(RUN/"temperature/paired.csv")
    paired = paired[(paired.left == JOLT) & (paired.right == TOKEN)].sort_values("temperature")

    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), layout="constrained")
    for method, color, marker, label in [(JOLT, ORANGE, "D", "JOLT ($\\lambda=1$)"),
                                         (TOKEN, BLUE, "o", "JOLT-token")]:
        g = df[df.method == method].sort_values("temperature")
        series(axes[0], 100*g.tpr.to_numpy(), 100*g.tpr_lo.to_numpy(), 100*g.tpr_hi.to_numpy(),
               color, marker, label)
    axis(axes[0], "(a) Detection", "TPR at 1% FPR (%)")
    axes[0].set_ylim(0, 100)

    series(axes[1], 100*paired.tpr_difference.to_numpy(), 100*paired.tpr_lo.to_numpy(),
           100*paired.tpr_hi.to_numpy())
    axes[1].axhline(0, color=".55", lw=.7, ls=":")
    axis(axes[1], "(b) JOLT minus JOLT-token (paired)", "TPR difference (pp)")
    axes[1].set_ylim(-5, 60)

    g = df[df.method == JOLT].sort_values("temperature")
    series(axes[2], 100*g.commit_slots_replaced.to_numpy())
    axis(axes[2], "(c) Order-channel activity", "Commit slots replaced (%)")
    axes[2].set_ylim(0, 20)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "temperature_sensitivity")
