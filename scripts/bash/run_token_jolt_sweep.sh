#!/bin/bash
#   bash scripts/bash/run_token_jolt_sweep.sh
set -euo pipefail

SCRIPT=$(realpath "${BASH_SOURCE[0]}")
PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../.." && pwd)}
VENV=${VENV:-"$PROJECT_DIR/venv"}
ACCOUNT=${ACCOUNT:-general}
PARTITION=${PARTITION:-gpu}
CONSTRAINT=${CONSTRAINT:-"ampere|adalovelace"}
GENERATION_GPUS=${GENERATION_GPUS:-gpu:1}
PPL_GPUS=${PPL_GPUS:-gpu:2}
LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}

export PROJECT_DIR VENV
export HF_HOME=${HF_HOME:-"$PROJECT_DIR/huggingface"}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

if [[ -z "${STAGE:-}" ]]; then
    mkdir -p "$LOG_DIR"
    COMMON=(--parsable --account="$ACCOUNT" --partition="$PARTITION"
            --constraint="$CONSTRAINT" --cpus-per-task=8 --kill-on-invalid-dep=yes)
    generation_job=$(sbatch "${COMMON[@]}" --array=0-3%4 --gres="$GENERATION_GPUS" \
        --mem=80G --time=36:00:00 --job-name=token-jolt-delta \
        --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err" \
        --export=ALL,STAGE=generate "$SCRIPT")
    generation_job=${generation_job%%;*}
    post_job=$(sbatch "${COMMON[@]}" --gres="$PPL_GPUS" --mem=120G --time=36:00:00 \
        --dependency="afterok:$generation_job" --job-name=token-jolt-figure \
        --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
        --export=ALL,STAGE=post "$SCRIPT")
    printf 'Generation array: %s (4 tasks, 4 GPUs)\nPost-processing: %s (afterok:%s)\n' \
        "$generation_job" "$post_job" "$generation_job"
    exit 0
fi

if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Python environment not found: $VENV (set VENV to your Rutgers venv)" >&2
    exit 1
fi
source "$VENV/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_DIR"

if [[ "$STAGE" == generate ]]; then
    shard=${SLURM_ARRAY_TASK_ID:?Expected a four-task Slurm array}
    python -m scripts.experiments.quality dev --temperature 0.5 \
        --shard "$shard" --num-shards 4 \
        --methods zurich:delta=7 zurich:delta=8 zurich:delta=10 zurich:delta=12
elif [[ "$STAGE" == post ]]; then
    python -m scripts.experiments.quality ppl-dev --temperature 0.5
    python -m scripts.experiments.quality plan --temperature 0.5
    (
        cd "$PROJECT_DIR/scripts/graphs"
        python plot_detection_quality.py
        python plot_strength_sweeps.py
    )
    printf 'Updated Figure 2: %s/paper/figures/detection_quality.pdf\n' "$PROJECT_DIR"
    printf 'Updated sweep figure: %s/paper/figures/strength_sweeps.pdf\n' "$PROJECT_DIR"
else
    echo "Unknown STAGE: $STAGE" >&2
    exit 2
fi
