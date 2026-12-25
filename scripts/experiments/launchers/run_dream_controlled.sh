#!/bin/bash
set -euo pipefail
BASE=/scratch/ef594/waterdiffusion-followup
PROJECT=/scratch/ef594/waterdiffusion
PYTHON=/scratch/ef594/scifact-cascade/env/bin/python
export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PROJECT"
stage=$1
shift
if [[ $stage == generate ]]; then
    export PYTHONPATH="$BASE/dream-deps:$PYTHONPATH"
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
        set -- --shard "$SLURM_ARRAY_TASK_ID" --num-shards "${DREAM_NUM_SHARDS:-4}" "$@"
    fi
fi
cd "$PROJECT"
exec "$PYTHON" -u -m scripts.experiments.dream_controlled "$stage" "$@"
