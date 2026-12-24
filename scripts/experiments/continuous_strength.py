"""Continuous watermark-strength and detection-by-length reanalysis of existing dev generations."""
import csv
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom

RUN = Path("/scratch/ef594/waterdiffusion-followup/runs/followup")
DEV = RUN / "quality/dev/T0.5"
CAL = RUN / "calibration/calibration/T0.5"
VOCAB = 126349
LENGTHS = [50, 100, 150, 200, 250]
STRENGTH_METHODS = [
    "none", "order:order=1", "order:order=2",
    "dgmark:beam=1", "dgmark:beam=3", "dgmark:beam=5",
    "zurich:delta=1", "zurich:delta=2", "zurich:delta=2.5", "zurich:delta=3",
    "zurich:delta=3.5", "zurich:delta=4", "zurich:delta=5", "zurich:delta=6",
    "joint:delta=1,order=0.5", "joint:delta=2,order=0.5",
    "joint:delta=3,order=0.5", "joint:delta=4,order=0.5",
    "joint:delta=1,order=1", "joint:delta=2,order=1",
    "joint:delta=3,order=1", "joint:delta=4,order=1",
    "joint:delta=1,order=2", "joint:delta=2,order=2",
    "joint:delta=3,order=2", "joint:delta=4,order=2",
]
LENGTH_METHODS = [
    "none", "dgmark:beam=5",
    "zurich:delta=4", "zurich:delta=6",
    "joint:delta=4,order=0.5", "joint:delta=3,order=2", "joint:delta=4,order=2",
]


def read_shards(directory):
    return [json.loads(line) for path in sorted(directory.glob("gen_shard_*.jsonl"))
            for line in path.read_text().splitlines() if line.strip()]


def green(ids):
    """Return (green count, number of unique adjacent pairs), matching JointWatermark."""
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) < 2:
        return 0, 0
    pairs = np.unique(np.column_stack([ids[:-1], ids[1:]]), axis=0)
    z = pairs[:, 0] + pairs[:, 1] * VOCAB + 42
    with np.errstate(over="ignore"):
        z = z + np.int64(-7046029254386353131)
        z = (z ^ (z >> 30)) * np.int64(-4658895280553007687)
        z = (z ^ (z >> 27)) * np.int64(-7723592293110705685)
        z = z ^ (z >> 31)
    return int(np.sum((z & ((1 << 53) - 1)) / float(1 << 53) < 0.25)), len(pairs)


def parity(ids, prompt_len):
    ids = np.asarray(ids, dtype=np.int64)
    return float(np.mean(ids % 2 == (prompt_len + np.arange(len(ids)) + 1) % 2))


def score(row, length, method=None):
    ids = row["response_ids"][:length]
    if (method or row["method"]).startswith("dgmark"):
        return parity(ids, row["prompt_len"])
    count, n = green(ids)
    return -math.log10(max(float(binom.sf(count - 1, max(n, 1), 0.25)), np.finfo(float).tiny))


def zscore(row, length=None):
    ids = row["response_ids"][:length] if length else row["response_ids"]
    c, n = green(ids)
    return (c - 0.25 * n) / math.sqrt(0.25 * 0.75 * n) if n else 0.0


def green_rate(row, length=None):
    ids = row["response_ids"][:length] if length else row["response_ids"]
    c, n = green(ids)
    return c / n if n else 0.0


def main():
    dev = read_shards(DEV)
    cal = read_shards(CAL)
    # Verify reconstructed green detector against saved full-response scores.
    sample = [r for r in dev if r.get("family") == "joint" and r["observed_tokens"] > 10][:20]
    assert all(abs(score(r, r["observed_tokens"]) - r["green_score"]) < 1e-9 for r in sample)
    ppl = defaultdict(dict)
    for line in (DEV / "ppl_Qwen_Qwen2.5-32B-Instruct.jsonl").read_text().splitlines():
        r = json.loads(line)
        ppl[r["pid"]][r["method"]] = r["log_ppl"]

    by_method = defaultdict(list)
    for r in dev:
        by_method[r["method"]].append(r)
    null_rows = [r for r in cal if r["method"] == "none"]

    # (1) Continuous strength per configuration (low-confidence remasking only).
    out = DEV / "continuous_strength.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "family", "delta", "order", "remasking", "n",
                    "mean_green_rate", "mean_z", "mean_green_score", "mean_log_ppl", "dlog_ppl"])
        for m in STRENGTH_METHODS:
            rs = by_method[m]
            fam = ("jolt_token" if m.startswith("zurich:") else
                   "jolt" if m.startswith("joint:") else
                   "dgmark" if m.startswith("dgmark") else
                   "order" if m.startswith("order:") else "none")
            delta = order = 0.0
            for part in m.split(":")[-1].split(","):
                if part.startswith("delta="):
                    delta = float(part.split("=")[1])
                if part.startswith("order="):
                    order = float(part.split("=")[1])
            remask = rs[0].get("remasking", "low_confidence")
            paired = [r for r in rs if m in ppl[r["pid"]] and "none" in ppl[r["pid"]]]
            mp = float(np.mean([ppl[r["pid"]][m] for r in paired]))
            dlog = mp - float(np.mean([ppl[r["pid"]]["none"] for r in paired]))
            w.writerow([m, fam, delta, order, remask, len(rs),
                        float(np.mean([green_rate(r) for r in rs])),
                        float(np.mean([zscore(r) for r in rs])),
                        float(np.mean([r["green_score"] for r in rs])), mp, dlog])

    # (2) TPR by observed prefix length with length-specific calibration and a fixed cohort.
    indexed = {m: {r["pid"]: r for r in by_method[m]} for m in LENGTH_METHODS}
    out = DEV / "continuous_length.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "length", "n", "tpr", "fpr", "mean_green_rate", "mean_z", "cutoff"])
        for L in LENGTHS:
            eligible = sorted(set.intersection(*(set(p for p, r in d.items()
                                                    if r["observed_tokens"] >= L)
                                                for d in indexed.values())))
            cutoffs = {}
            for m in LENGTH_METHODS:
                neg = sorted((score(r, L, m) for r in null_rows if r["observed_tokens"] >= L), reverse=True)
                cutoffs[m] = neg[int(0.01 * len(neg))]
            for m in LENGTH_METHODS:
                rs = [indexed[m][p] for p in eligible]
                scores = [score(r, L, m) for r in rs]
                cutoff = cutoffs[m]
                w.writerow([m, L, len(rs), float(np.mean([s > cutoff for s in scores])),
                            0.01,
                            float(np.mean([green_rate(r, L) for r in rs])),
                            float(np.mean([zscore(r, L) for r in rs])), cutoff])
    print("wrote", DEV / "continuous_strength.csv", DEV / "continuous_length.csv")


if __name__ == "__main__":
    main()
