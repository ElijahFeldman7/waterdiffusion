"""Build the paired scheduler comparison from saved prompt-level data."""
from decimal import Decimal, ROUND_HALF_UP

from paper_style import SCHED, TABLES, interval, pd


def main():
    paired = pd.read_csv(SCHED / "paired.csv")
    replay = pd.read_csv(SCHED / "replay_per_prompt.csv")
    replay = replay[replay.phase_scope == "phase"]
    rows = [
        r"\begin{tabular}{@{}ccc@{}}",
        r"\toprule",
        r"& Completed & Identical-state \\",
        r"$(\delta,\lambda)$ & $\Delta$TPR (pp) & $\Delta$Energy \\",
        r"\midrule",
    ]
    for delta, strength in [(0, 1), (0, 2), (2, 1), (2, 2)]:
        method = f"joint:delta=2,order={strength}" if delta else f"order:order={strength}"
        row = paired[(paired.left == method) & (paired.right == method + ",shuffle=1")].iloc[0]
        group = replay[replay.delta == delta].groupby(["pid", "arm"])[["slots", "energy_vs_confidence"]].sum()
        gain = (group.energy_vs_confidence / group.slots).unstack()
        diff = gain[f"order_{strength}"] - gain[f"shuffled_{strength}"]
        lo, hi = interval(diff)
        tpr = f"{(Decimal(str(row.tpr_difference)) * 100).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+}"
        energy = f"{diff.mean():+.4f}"
        setting = f"$({delta},{strength})$"
        if (delta, strength) == (2, 2):
            setting = r"$\mathbf{(2,2)}$"
            tpr = r"\textbf{" + tpr + "}"
            energy = r"\textbf{" + energy + "}"
        rows.append(f"{setting} & {tpr} & {energy}" + r" \\")
        rows.append(f"& $[{100*row.tpr_lo:.1f}, {100*row.tpr_hi:.1f}]$ & $[{lo:.4f}, {hi:.4f}]$" + r" \\")
        if (delta, strength) != (2, 2):
            rows.append(r"\addlinespace[2pt]")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "scheduler_effect.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
