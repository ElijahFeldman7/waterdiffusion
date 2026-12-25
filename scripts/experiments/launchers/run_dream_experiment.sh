#!/bin/bash
#   bash scripts/experiments/launchers/run_dream_experiment.sh
set -euo pipefail

BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
SHARDS=4

if [[ -z "${STAGE:-}" ]]; then
    SCRIPT=$(realpath "${BASH_SOURCE[0]}")
    export PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../../.." && pwd)}
    LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
    mkdir -p "$LOG_DIR"
    common=(--parsable --account="${ACCOUNT:-general}" --partition="${PARTITION:-gpu}"
            --constraint="${CONSTRAINT:-ampere|adalovelace}" --cpus-per-task=8 --requeue
            --open-mode=append --kill-on-invalid-dep=yes)
    generation=$(sbatch "${common[@]}" --array="${DREAM_ARRAY:-0-$((SHARDS - 1))}" --gres=gpu:1 \
        --mem=80G --time=24:00:00 --job-name=dream-sweep \
        --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err" \
        --export=ALL,STAGE=generate "$SCRIPT")
    generation=${generation%%;*}
    post=$(sbatch "${common[@]}" --dependency="afterok:$generation" --gres="${POST_GPUS:-gpu:2}" \
        --mem=120G --time=12:00:00 --job-name=dream-sweep-post \
        --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
        --export=ALL,STAGE=post "$SCRIPT")
    echo "Generation array: $generation"
    echo "Scoring and report: ${post%%;*} (after $generation)"
    exit 0
fi

export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PROJECT_DIR"
if [[ $STAGE == generate ]]; then export PYTHONPATH="$BASE/dream-deps:$PYTHONPATH"; fi
cd "$PROJECT_DIR"
exec "$PYTHON" -u -m scripts.experiments.dream_run "$STAGE" --num-shards "$SHARDS"
