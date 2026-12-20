import argparse
import gzip
import json

import pandas as pd

from scripts.experiments.common import (
    Generator, add_options, calibration_dir, dgmark, directory, generate_run, joint,
    load_frame, paired_comparison, ppl, settings, splits, summarize, zurich,
)

ARMS = ["none", zurich(2), dgmark()] + [joint(d, s, shuffled) for d in (0, 2)
        for s in (1, 2) for shuffled in (False, True)]


def replay_summary(path, prompts):
    seen = set()
    records = []
    for file in sorted(path.glob("replay_shard_*.jsonl.gz")):
        with gzip.open(file, "rt") as handle:
            for line in handle:
                trace = json.loads(line)
                key = (trace["pid"], trace["method"])
                if key in seen:
                    continue
                seen.add(key)
                for step in trace["steps"]:
                    for name, arm in step["arms"].items():
                        records.append({"pid": trace["pid"], "delta": trace["delta"], "phase": step["phase"],
                                        "block_phase": step["block_phase"],
                                        "arm": name, "slots": step["commit_slots"], "replaced": arm["replaced"],
                                        "changed": int(arm["replaced"] > 0), "steps": 1,
                                        "cutoff_gap": step["cutoff_log_confidence_gap"],
                                        "probability_gap": step["cutoff_confidence_gap"],
                                        "confidence_regret": arm["confidence_regret"],
                                        "energy_gain": arm["energy_gain"],
                                        "energy_vs_confidence": arm["energy_vs_confidence"]})
    expected = {(r["pid"], m) for r in prompts for m in ("none", zurich(2))}
    if seen != expected:
        raise ValueError(f"Incomplete replay data in {path}: {len(seen)}/{len(expected)} trajectories")
    df = pd.DataFrame(records).melt(
        id_vars=[c for c in records[0] if c not in ("phase", "block_phase")],
        value_vars=["phase", "block_phase"], var_name="phase_scope", value_name="step_phase"
    ).rename(columns={"step_phase": "phase"})
    group_cols = ["delta", "phase_scope", "phase", "arm"]
    summary = df.groupby(group_cols).agg(n_prompts=("pid", "nunique"), slots=("slots", "sum"),
        replaced=("replaced", "sum"), changed=("changed", "sum"), steps=("steps", "sum"),
        n_cutoffs=("cutoff_gap", "count"),
        cutoff_log_confidence_gap=("cutoff_gap", "mean"), cutoff_confidence_gap=("probability_gap", "mean"),
        confidence_regret=("confidence_regret", "sum"),
        energy_gain=("energy_gain", "sum"), energy_vs_confidence=("energy_vs_confidence", "sum")).reset_index()
    summary["pct_slots_replaced"] = 100 * summary.replaced / summary.slots
    summary["pct_steps_changed"] = 100 * summary.changed / summary.steps
    for col in ("energy_gain", "energy_vs_confidence", "confidence_regret"):
        summary[col + "_per_commit"] = summary[col] / summary.slots
    summary.to_csv(path / "replay_summary.csv", index=False)
    df.groupby(["pid"] + group_cols).agg({"slots": "sum", "replaced": "sum", "steps": "sum", "changed": "sum",
        "cutoff_gap": "mean", "probability_gap": "mean", "confidence_regret": "sum", "energy_gain": "sum", "energy_vs_confidence": "sum"}
    ).reset_index().to_csv(path / "replay_per_prompt.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "generate", "calibrate", "ppl", "report"])
    add_options(parser)
    args = parser.parse_args()
    settings(args)
    prompts = splits(args)
    temps = args.temperature or [0.5]
    engine = Generator(args) if args.stage in ("replay", "generate", "calibrate") else None
    for temp in temps:
        path = directory(args, "scheduler", "pilot", temp)
        if args.stage in ("replay", "generate"):
            generate_run(args, path, prompts["pilot"], ["none", zurich(2)], temp, engine, replay=True)
            if args.stage == "generate":
                generate_run(args, path, prompts["pilot"], args.methods or ARMS, temp, engine)
        elif args.stage == "calibrate":
            generate_run(args, calibration_dir(args, temp), prompts["calibration"], ["none"], temp, engine)
        elif args.stage == "ppl":
            ppl(args, [path])
        else:
            df = load_frame(path, prompts["pilot"], ARMS, args.ppl_model)
            null = load_frame(calibration_dir(args, temp), prompts["calibration"], ["none"])
            summary = summarize(df, null)
            summary.to_csv(path / "summary.csv", index=False)
            comparisons = []
            for delta, baseline in [(0, "none"), (2, zurich(2))]:
                for strength in (1, 2):
                    arm, shuffled = joint(delta, strength), joint(delta, strength, True)
                    for right in (baseline, shuffled):
                        comparisons.append(paired_comparison(df, null, arm, right))
                    if delta == 0:
                        comparisons.append(paired_comparison(df, null, arm, dgmark()))
            pd.DataFrame(comparisons).to_csv(path / "paired.csv", index=False)
            replay_summary(path, prompts["pilot"])


if __name__ == "__main__":
    main()
