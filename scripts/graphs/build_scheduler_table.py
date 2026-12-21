"""Build the paired scheduler comparison from saved prompt-level data."""
from decimal import Decimal, ROUND_HALF_UP

from paper_style import SCHED, TABLES, pd


def percent(value):
    rounded = (Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return str(rounded)


def main():
    summary = pd.read_csv(SCHED / "summary.csv").set_index("method")
    replay = pd.read_csv(SCHED / "replay_summary.csv")
    replay = replay[replay.phase_scope == "phase"]
    replay = replay.groupby(["delta", "arm"])[["slots", "replaced", "energy_vs_confidence"]].sum()
    rows = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Guided and shuffled scheduling at $T=0.5$ ($n=80$). Replay reports the shared override rate and the guided minus shuffled green-energy gain per commit.}",
        r"\label{tab:scheduler_effect}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{TPR (\%)} & \multicolumn{2}{c}{Same-state replay} \\",
        r"\cmidrule(lr){2-3} \cmidrule(l){4-5}",
        r"Configuration & Guided & Shuffled & Override (\%) & Gain diff. \\",
        r"\midrule",
    ]
    for delta, strength in [(0, 1), (0, 2), (2, 1), (2, 2)]:
        guided = f"joint:delta=2,order={strength}" if delta else f"order:order={strength}"
        shuffled = guided + ",shuffle=1"
        guided_replay = replay.loc[(delta, f"order_{strength}")]
        shuffled_replay = replay.loc[(delta, f"shuffled_{strength}")]
        if (guided_replay.slots, guided_replay.replaced) != (shuffled_replay.slots, shuffled_replay.replaced):
            raise ValueError("Guided and shuffled replay must match override counts")
        replacement = 100 * guided_replay.replaced / guided_replay.slots
        gain_diff = (guided_replay.energy_vs_confidence - shuffled_replay.energy_vs_confidence) / guided_replay.slots
        method = "JOLT" if delta else "Order-only"
        intensity = "weak" if strength == 1 else "strong"
        rows.append(" & ".join([
            f"{method}, {intensity}", percent(summary.at[guided, "tpr"]), percent(summary.at[shuffled, "tpr"]),
            f"{replacement:.1f}", f"{gain_diff:+.4f}",
        ]) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABLES / "scheduler_effect.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
