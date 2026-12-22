#!/bin/bash
set -euo pipefail
ROOT=/scratch/ef594/waterdiffusion-followup
PYTHON=/scratch/ef594/scifact-cascade/env/bin/python
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/deps:$ROOT/project"
export OMP_NUM_THREADS=4
cd "$ROOT/project"
stage=$1
shift
if [[ $stage == check ]]; then
    "$PYTHON" -m scripts.theoretical.check
    exit
fi
run_stage() {
    "$PYTHON" -u -m scripts.theoretical.campaign --root "$ROOT/runs/theoretical" \
        --revision "$(<"$ROOT/llada_revision.txt")" "$@"
}
case "$stage" in
    array)
        run_stage all --shard "${SLURM_ARRAY_TASK_ID:?}" --num-shards 16
        ;;
    finish)
        run_stage score
        run_stage report
        ;;
    *)
        run_stage "$stage" "$@"
        ;;
esac
