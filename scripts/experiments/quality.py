import argparse
import json

import numpy as np
import pandas as pd

from scripts.benchmark import stable_seed
from scripts.experiments.common import (
    TEMPERATURES, Generator, add_options, calibrated, calibration_dir, dgmark, directory, generate_run,
    joint, load_frame, paired_comparison, plot_points, ppl, save_config, settings,
    splits, summarize, write_json, zurich,
)

DGMARK = [dgmark(b) for b in (1, 3, 5)]
CONTROLS = ["none", joint(0, 1), joint(0, 2)]
GRID = CONTROLS + DGMARK + [zurich(d, random) for random in (True, False) for d in (1, 2, 2.5, 3, 3.5, 4, 5, 6)] + [
    joint(d, s) for d in (1, 2, 3, 4) for s in (0.5, 1, 2)
]


def select_pairs(summary, costs, tolerance):
    chosen = []
    for label, target in zip(("low", "middle", "high"), costs):
        nearby = summary[(summary.dlog_ppl - target).abs() <= tolerance]
        baselines = list(nearby[nearby.family == "zurich"].itertuples())
        if not baselines:
            chosen.append({"label": label, "target": target, "status": "unmatched"})
            continue
        z = max(baselines, key=lambda r: (r.tpr, -abs(r.dlog_ppl - target)))
        candidates = [j for j in nearby[nearby.family == "joint"].itertuples()
                      if abs(z.dlog_ppl - j.dlog_ppl) <= tolerance]
        if not candidates:
            chosen.append({"label": label, "target": target, "status": "unmatched", "zurich": z.method})
            continue
        j = max(candidates, key=lambda r: (r.tpr, -abs(r.dlog_ppl - z.dlog_ppl)))
        dg = [r for r in nearby[nearby.family == "dgmark"].itertuples()
              if abs(r.dlog_ppl - j.dlog_ppl) <= tolerance]
        best_dg = max(dg, key=lambda r: (r.tpr, -abs(r.dlog_ppl - j.dlog_ppl))) if dg else None
        chosen.append({"label": label, "target": target, "status": "matched", "zurich": z.method,
                       "joint": j.method, "zurich_dev_cost": z.dlog_ppl, "joint_dev_cost": j.dlog_ppl,
                       "dgmark": best_dg.method if best_dg else None,
                       "dgmark_dev_cost": best_dg.dlog_ppl if best_dg else None})
    return chosen


def refinements(summary, costs, tolerance):
    """Suggest tested-grid interpolants at targets and near the opposing method's cost."""
    tried = set(summary.method)
    proposed = set()
    for family in ("zurich", "joint"):
        group = summary[summary.family == family].copy()
        opponent = summary[summary.family == ("joint" if family == "zurich" else "zurich")]
        targets = list(costs)
        for cost in costs:
            nearby = opponent[(opponent.dlog_ppl - cost).abs() <= tolerance]
            if not nearby.empty:
                targets.append(float(nearby.sort_values("tpr", ascending=False).iloc[0].dlog_ppl))
        for (strength, remasking), curve in group.groupby(["order", "remasking"]):
            curve = curve.sort_values("delta")
            for target in targets:
                if (curve.dlog_ppl - target).abs().min() <= tolerance / 3:
                    continue
                for a, b in zip(curve.itertuples(), list(curve.itertuples())[1:]):
                    if (a.dlog_ppl - target) * (b.dlog_ppl - target) < 0:
                        d = a.delta + (b.delta - a.delta) * (target - a.dlog_ppl) / (b.dlog_ppl - a.dlog_ppl)
                        d = round(d, 2)
                        if min(abs(d - a.delta), abs(d - b.delta)) >= 0.05:
                            proposed.add(zurich(d, remasking == "random") if family == "zurich" else joint(d, strength))
    return sorted(proposed - tried)


def lock_path(args, temp):
    return directory(args, "quality", "dev", temp) / "lock.json"


def locked(args, temp):
    return json.loads(lock_path(args, temp).read_text())


def heldout_methods(lock):
    return list(dict.fromkeys(lock["controls"] + lock["dgmark"] + [
        p[f] for p in lock["points"] for f in ("zurich", "joint")]))


def development(args, temp, prompts):
    path = directory(args, "quality", "dev", temp)
    df = load_frame(path, prompts["dev"], ppl_model=args.ppl_model)
    if not set(GRID) <= set(df.method):
        raise ValueError("Initial development grid is incomplete")
    null = load_frame(calibration_dir(args, temp), prompts["calibration"], ["none"])
    summary = summarize(df, null)
    summary.to_csv(path / "summary.csv", index=False)
    return summary, null


def blind_quality(args, path, df, lock):
    middle = next(p for p in lock["points"] if p["label"] == "middle")
    j = df[df.method == middle["joint"]].set_index("pid")
    baselines = [middle["zurich"]] + ([middle["dgmark"]] if middle["dgmark"] else [])
    rng = np.random.default_rng(stable_seed(args.seed, "blind-quality", str(path)))
    prompts = rng.choice(sorted(j.index), min(args.blind_size, len(j)), replace=False)
    pairs = [(baseline, pid) for baseline in baselines for pid in prompts]
    baseline_rows = df[df.method.isin(baselines)].set_index(["method", "pid"])
    sheets, keys = [], []
    for i, idx in enumerate(rng.permutation(len(pairs))):
        baseline, pid = pairs[idx]
        arms = [{"method": baseline, **baseline_rows.loc[(baseline, pid)].to_dict()},
                {"method": middle["joint"], **j.loc[pid].to_dict()}]
        if rng.integers(2):
            arms.reverse()
        sheets.append({"id": i, "prompt": arms[0]["prompt"], "answer_a": arms[0]["completion"],
                       "answer_b": arms[1]["completion"], "preference_a_b_tie": "", "notes": ""})
        keys.append({"id": i, "pid": pid, "baseline": baseline,
                     "method_a": arms[0]["method"], "method_b": arms[1]["method"]})
    for filename, rows in [("blind_quality.csv", sheets), ("blind_quality_key.csv", keys)]:
        output = path / filename
        if not output.exists():
            pd.DataFrame(rows).to_csv(output, index=False)
    if args.ratings:
        ratings = pd.read_csv(args.ratings).merge(pd.read_csv(path / "blind_quality_key.csv"), on="id", validate="one_to_one")
        results = []
        for baseline, group in ratings.groupby("baseline"):
            choices = group.preference_a_b_tie.fillna("").astype(str).str.lower().str.strip()
            joint_wins = ((choices.eq("a") & group.method_a.eq(middle["joint"])) |
                          (choices.eq("b") & group.method_b.eq(middle["joint"]))).sum()
            valid = choices.isin(["a", "b", "tie"]).sum()
            ties = choices.eq("tie").sum()
            results.append({"baseline": baseline, "n_rated": valid, "joint": joint_wins,
                            "baseline_wins": valid - joint_wins - ties, "ties": ties})
        pd.DataFrame(results).to_csv(path / "blind_quality_results.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "calibrate", "ppl-dev", "plan", "refine", "lock", "test", "ppl-test", "report"])
    add_options(parser)
    parser.add_argument("--costs", nargs=3, type=float, default=[0.05, 0.107, 0.172])
    parser.add_argument("--tolerance", type=float, default=0.025)
    parser.add_argument("--blind-size", type=int, default=100)
    parser.add_argument("--ratings")
    args = parser.parse_args()
    settings(args)
    prompts = splits(args)
    temps = args.temperature or TEMPERATURES
    if args.ratings and len(temps) != 1:
        parser.error("Use one temperature when importing blinded ratings")
    engine = Generator(args) if args.stage in ("dev", "test", "calibrate", "refine") else None
    for temp in temps:
        dev = directory(args, "quality", "dev", temp)
        test = directory(args, "quality", "test", temp)
        if args.stage == "calibrate":
            generate_run(args, calibration_dir(args, temp), prompts["calibration"], ["none"], temp, engine)
        elif args.stage == "dev":
            generate_run(args, dev, prompts["dev"], args.methods or GRID, temp, engine)
        elif args.stage == "ppl-dev":
            ppl(args, [dev])
        elif args.stage == "refine":
            suggestions = args.methods or json.loads((dev / "refinements.json").read_text())["methods"]
            if suggestions:
                generate_run(args, dev, prompts["dev"], suggestions, temp, engine)
        elif args.stage in ("plan", "lock"):
            summary, null = development(args, temp, prompts)
            points = select_pairs(summary, args.costs, args.tolerance)
            suggestions = refinements(summary, args.costs, args.tolerance)
            write_json(dev / "refinements.json", {"points": points, "methods": suggestions})
            if args.stage == "plan":
                continue
            if any(p["status"] == "unmatched" for p in points):
                raise ValueError(f"Quality targets not matched at T={temp}. See {dev / 'refinements.json'}")
            else:
                save_config(lock_path(args, temp), {"temperature": temp, "tolerance": args.tolerance,
                            "points": points, "dgmark": sorted(summary[summary.family == "dgmark"].method),
                            "controls": CONTROLS,
                            "thresholds": calibrated(null)})
        elif args.stage == "test":
            generate_run(args, test, prompts["test"], heldout_methods(locked(args, temp)), temp, engine)
        elif args.stage == "ppl-test":
            ppl(args, [test])
        else:
            lock = locked(args, temp)
            df = load_frame(test, prompts["test"], heldout_methods(lock), args.ppl_model)
            null = load_frame(calibration_dir(args, temp), prompts["calibration"], ["none"])
            if calibrated(null) != lock["thresholds"]:
                raise ValueError("Independent calibration scores changed after the lock")
            summary = summarize(df, null)
            summary.to_csv(test / "summary.csv", index=False)
            costs = summary.set_index("method").dlog_ppl
            comparisons = []
            for point in lock["points"]:
                for baseline in [point["zurich"]] + lock["dgmark"]:
                    cost_gap = float(costs[point["joint"]] - costs[baseline])
                    comparisons.append({"cohort": "all", "target": point["label"], "target_cost": point["target"],
                                        "cost_gap": cost_gap, "within_tolerance": abs(cost_gap) <= lock["tolerance"],
                                        "selected_on_dev": baseline in (point["zurich"], point["dgmark"]),
                                        **paired_comparison(df, null, point["joint"], baseline)})
                    if df.legacy_seen.any() and (~df.legacy_seen).any():
                        pair = paired_comparison(df[~df.legacy_seen], null, point["joint"], baseline)
                        comparisons.append({"cohort": "legacy_unseen", "target": point["label"],
                                            "target_cost": point["target"],
                                            "cost_gap": pair["quality_difference"],
                                            "within_tolerance": abs(pair["quality_difference"]) <= lock["tolerance"],
                                            "selected_on_dev": baseline in (point["zurich"], point["dgmark"]),
                                            **pair})
            pd.DataFrame(comparisons).to_csv(test / "paired.csv", index=False)
            plot_points(summary, test / "tpr_vs_quality.png", "dlog_ppl", "Δ log PPL from unwatermarked")
            plot_points(summary, test / "tpr_vs_time.png", "gen_time_s", "Inference time (seconds)")
            blind_quality(args, test, df, lock)


if __name__ == "__main__":
    main()
