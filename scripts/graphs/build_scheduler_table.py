"""Build the paired scheduler comparison from saved prompt-level data."""
from decimal import Decimal, ROUND_HALF_UP

from paper_style import SCHED, TABLES, pd


def percent(value, *, signed=False):
    rounded = (Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded:+}" if signed else str(rounded)


def main():
    summary = pd.read_csv(SCHED / "summary.csv").set_index("method")
    replay = pd.read_csv(SCHED / "replay_per_prompt.csv")
    replay = replay[replay.phase_scope == "phase"]
    replay_summary = pd.read_csv(SCHED / "replay_summary.csv")
    replay_summary = replay_summary[replay_summary.phase_scope == "phase"]
    rows = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Score-guided} & \multicolumn{2}{c}{Shuffled} & \multicolumn{2}{c}{Same-state replay} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"Method & TPR (\%) & $\Delta\log\mathrm{PPL}$ & TPR (\%) & $\Delta\log\mathrm{PPL}$ & Replaced (\%) & $\Delta$Energy \\",
        r"\midrule",
    ]
    for delta, strength in [(0, 1), (0, 2), (2, 1), (2, 2)]:
        guided = f"joint:delta=2,order={strength}" if delta else f"order:order={strength}"
        shuffled = guided + ",shuffle=1"
        group = replay[replay.delta == delta].groupby(["pid", "arm"])[["slots", "energy_vs_confidence"]].sum()
        gain = (group.energy_vs_confidence / group.slots).unstack()
        diff = gain[f"order_{strength}"] - gain[f"shuffled_{strength}"]
        replay_arm = replay_summary[(replay_summary.delta == delta) & (replay_summary.arm == f"order_{strength}")]
        replacement = 100 * replay_arm.replaced.sum() / replay_arm.slots.sum()
        method = "JOLT" if delta else "Order-only"
        intensity = "weak" if strength == 1 else "strong"
        guided_tpr = percent(summary.at[guided, "tpr"])
        shuffled_tpr = percent(summary.at[shuffled, "tpr"])
        guided_cost = f'{summary.at[guided, "dlog_ppl"]:.3f}'
        shuffled_cost = f'{summary.at[shuffled, "dlog_ppl"]:.3f}'
        if float(guided_tpr) >= float(shuffled_tpr):
            guided_tpr = r"\textbf{" + guided_tpr + "}"
        else:
            shuffled_tpr = r"\textbf{" + shuffled_tpr + "}"
        if float(guided_cost) <= float(shuffled_cost):
            guided_cost = r"\textbf{" + guided_cost + "}"
        else:
            shuffled_cost = r"\textbf{" + shuffled_cost + "}"
        rows.append(" & ".join([
            f"{method} ({intensity})", guided_tpr, guided_cost, shuffled_tpr, shuffled_cost,
            f"{replacement:.1f}", f"{diff.mean():+.4f}",
        ]) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "scheduler_effect.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
