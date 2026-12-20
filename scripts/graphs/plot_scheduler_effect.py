from paper_style import *

def main():
    paired = pd.read_csv(SCHED / "paired.csv")
    replay = pd.read_csv(SCHED / "replay_per_prompt.csv")
    replay = replay[replay.phase_scope == "phase"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25), sharey=True, layout="constrained")
    for y, (delta, strength) in enumerate([(0,1),(0,2),(2,1),(2,2)]):
        method = f"joint:delta=2,order={strength}" if delta else f"order:order={strength}"
        row = paired[(paired.left == method) & (paired.right == method + ",shuffle=1")].iloc[0]
        color = ORANGE if y == 3 else GRAY
        error(axes[0], 100*row.tpr_difference, y, 100*row.tpr_lo, 100*row.tpr_hi, color=color)
        group = replay[replay.delta == delta].groupby(["pid","arm"])[["slots","energy_vs_confidence"]].sum()
        gain = (group.energy_vs_confidence / group.slots).unstack()
        diff = gain[f"order_{strength}"] - gain[f"shuffled_{strength}"]
        lo, hi = interval(diff)
        error(axes[1], diff.mean(), y, lo, hi, color=color)
        print(delta, strength, diff.mean(), lo, hi)
    axes[0].set_yticks(range(4), ["$(0,1)$","$(0,2)$","$(2,1)$",r"$\mathbf{(2,2)}$"])
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[0].set_ylabel(r"$(\delta,\lambda)$")
    axes[0].invert_yaxis()
    for ax, title, label in zip(axes, ["(a) Completed responses","(b) Identical-state replay"],
                               ["Joint score − shuffled score\nTPR difference (pp)","Score-guided − shuffled\nGreen-energy gain per commit"]):
        ax.axvline(0, color=".6", lw=.7)
        ax.set_title(title)
        ax.set_xlabel(label)
        ax.set_ylim(3.65,-.45)
    axes[0].annotate("90.0% vs 41.3%", (48.75,3), xytext=(0,10), textcoords="offset points", ha="center", fontsize=7)
    axes[1].annotate(f"+{diff.mean():.4f} [{lo:.4f}, {hi:.4f}]", (.0885,3), xytext=(-3,10), textcoords="offset points", ha="right", fontsize=7)
    save(fig, "scheduler_effect")

if __name__ == "__main__":
    main()
