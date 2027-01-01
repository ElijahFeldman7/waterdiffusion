#!/bin/bash
#SBATCH --job-name=figure2
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
set -euo pipefail
BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
STAGE=${STAGE:-generate}
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PWD"

root=runs/figure2_highdelta
methods="none zurich:delta=7 zurich:delta=8 zurich:delta=10 zurich:delta=12"
revision=08b83a6feb34df1a6011b80c3c00c7563e963b07
common="--root $root --revision $revision --temperature 0.5"

if [[ $STAGE == generate ]]; then
    exec "$PYTHON" -u -m scripts.experiments.quality dev $common --methods $methods --num-shards 8
fi

cmp "$root/splits.json" runs/followup/splits.json  # same prompts as the main sweep
"$PYTHON" -u -m scripts.experiments.quality ppl-dev $common --num-shards 1 --shard 0
"$PYTHON" -u - $methods <<'EOF'
import sys
from pathlib import Path
from scripts.experiments import common as c

root = Path('runs/figure2_highdelta')
ids = __import__('json').loads((root / 'splits.json').read_text())
prompts = {k: [dict(pid=p) for p in ids[k]] for k in ('dev', 'calibration')}
dev = root / 'quality/dev/T0.5'
frame = c.load_frame(dev, prompts['dev'], sys.argv[1:], c.PPL_MODEL)
frame['legacy_seen'] = False
null = c.load_frame(Path('runs/followup/calibration/calibration/T0.5'), prompts['calibration'], ['none'])
summary = c.summarize(frame, null)
summary.to_csv(dev / 'summary.csv', index=False)
print(summary[['method', 'n', 'tpr', 'dlog_ppl', 'fpr']].to_string(index=False))
EOF
