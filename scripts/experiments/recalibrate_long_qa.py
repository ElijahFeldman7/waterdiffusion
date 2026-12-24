"""Recalibrate the 384-step QA test summaries at 1% FPR using all unwatermarked responses."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('runs/long_table_384/long_table_384')


def read(paths):
    return [json.loads(line) for path in paths for line in open(path)]


def threshold(scores, fpr=0.01):
    ordered = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(ordered[math.floor(fpr * len(ordered))])  # strict >, matches common.threshold


def main():
    out = []
    for model in ('llada', 'dream'):
        root = ROOT / model
        cal = read(sorted((root / 'calibration').glob('gen_shard_*.jsonl')))
        test = read(sorted((root / 'test').glob('gen_shard_*.jsonl')))
        null_cal = [r for r in cal if r['method'] == 'none']
        null_test = [r for r in test if r['method'] == 'none']
        null = null_cal + null_test
        thresholds = {col: threshold([r[col] for r in null]) for col in ('green_score', 'dg_score')}
        locked = {col: threshold([r[col] for r in null_cal]) for col in ('green_score', 'dg_score')}
        for m in dict.fromkeys(r['method'] for r in test):
            rows = [r for r in test if r['method'] == m]
            col = 'dg_score' if m.startswith('dgmark') else 'green_score'
            out.append(dict(model=model, method=m, detector=col, n=len(rows),
                            threshold=thresholds[col], locked_threshold=locked[col],
                            tpr=float(np.mean([r[col] > thresholds[col] for r in rows])),
                            fpr=float(np.mean([r[col] > thresholds[col] for r in null_test]))))
    df = pd.DataFrame(out)
    df.to_csv(ROOT / 'calibrated_1pct.csv', index=False)
    print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
