import argparse

import pandas as pd

from scripts.experiments.common import (
    Generator, add_options, calibration_dir, dgmark, directory, generate_run,
    joint, load_frame, paired_comparison, ppl, settings, splits, summarize, zurich,
)

TEMPS = (0.0, 0.3, 0.5, 0.7)


def methods(temp):
    arms = ["none", zurich(2, random=True), zurich(2), dgmark(), joint(0, 1), joint(2, 1)]
    if temp > 0:
        arms.append(dgmark(multinomial=True))
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "calibrate", "run", "ppl", "report"])
    add_options(parser)
    args = parser.parse_args()
    settings(args)
    prompts = splits(args)
    temperatures = args.temperature or TEMPS
    paths = [directory(args, "temperature", "pilot", t) for t in temperatures]
    if args.stage == "ppl":
        ppl(args, paths)
    elif args.stage in ("generate", "calibrate", "run"):
        engine = Generator(args)
        for temp, path in zip(temperatures, paths):
            if args.stage in ("calibrate", "run"):
                generate_run(args, calibration_dir(args, temp), prompts["calibration"], ["none"], temp, engine)
            if args.stage in ("generate", "run"):
                generate_run(args, path, prompts["pilot"], args.methods or methods(temp), temp, engine)
    else:
        summaries, pairs = [], []
        for temp, path in zip(temperatures, paths):
            df = load_frame(path, prompts["pilot"], methods(temp), args.ppl_model)
            null = load_frame(calibration_dir(args, temp), prompts["calibration"], ["none"])
            summaries.append(summarize(df, null))
            for left, right in [(joint(2, 1), zurich(2, random=True)), (joint(2, 1), zurich(2)),
                                (joint(0, 1), dgmark())]:
                pairs.append({"temperature": temp, **paired_comparison(df, null, left, right)})
        out = args.root / "temperature"
        report = pd.concat(summaries, ignore_index=True)
        report.to_csv(out / "summary.csv", index=False)
        pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for name, group in report[report.method != "none"].groupby("method"):
            group = group.sort_values("temperature")
            for ax, col in zip(axes, ("tpr", "dlog_ppl", "steps_changed")):
                if col == "steps_changed" and group.family.iloc[0] not in ("order", "joint"):
                    continue
                ax.plot(group.temperature, group[col], "o-", label=name)
        for ax, label in zip(axes, ("TPR at calibrated 1% FPR", "Δ log PPL", "Fraction of replayed steps changed")):
            ax.set(xlabel="Proposal temperature", ylabel=label)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "temperature.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
