"""JOLT robustness to word edits and rewriting (paper/figures/robustness.pdf), sized for one column."""
from paper_style import ROOT, pd, plt

COLOR = "#4a72b0"


def series(ax, x, group, label, style, marker):
    ax.fill_between(x, group.tpr_lo, group.tpr_hi, color=COLOR, alpha=.2, lw=.5)
    ax.plot(x, group.tpr, color=COLOR, ls=style, marker=marker, ms=3.5, lw=1.1, mec="white", mew=.4, label=label)


data = pd.read_csv(ROOT / "runs/robustness_jolt/robustness.csv")
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6})
fig, (left, right) = plt.subplots(1, 2, figsize=(3.35, 1.75), layout="constrained")
clean = data[(data.attack == "original") & (data.length == 300)]
for attack, label, style, marker in (("deletion", "Deletion", "-", "o"), ("substitution", "Substitution", "--", "X"),
                                     ("context_substitution", "Context-Aware\nSubstitution", ":", "s")):
    group = pd.concat([clean, data[data.attack == attack].sort_values("ratio")])
    series(left, group.ratio / 100, group, label, style, marker)
for attack, label, style, marker in (("original", "Original", "-", "o"), ("back_translation", "Back-Translation", "--", "X"),
                                     ("paraphrase", "Paraphrase", ":", "s")):
    group = data[data.attack == attack].sort_values("length")
    series(right, group.length, group, label, style, marker)
left.set(title="(a) Word edits", xlabel="Ratio", ylabel=r"TPR @ 1% FPR", ylim=(.45, 1.03),
         xticks=(0, .1, .2, .3, .4, .5), yticks=(.5, .6, .7, .8, .9, 1))
right.set(title="(b) Rewriting", xlabel="Tokens", ylim=(0, 1.05), xticks=(100, 200, 300, 400), yticks=(0, .2, .4, .6, .8, 1))
left.legend(frameon=False, loc="lower left", handlelength=2.4, borderaxespad=.1, labelspacing=.3)
right.legend(frameon=False, loc="center right", bbox_to_anchor=(1, .45), handlelength=2.4, borderaxespad=.1, labelspacing=.3)
for ax in (left, right):
    ax.grid(ls=":", lw=.5, color=".8")
    ax.set_axisbelow(True)
fig.savefig(ROOT / "paper/figures/robustness.pdf", bbox_inches="tight", pad_inches=.02)
