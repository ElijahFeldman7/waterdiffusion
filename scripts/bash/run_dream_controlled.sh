#!/bin/bash
#   bash scripts/bash/run_dream_controlled.sh
set -euo pipefail

SCRIPT=$(realpath "${BASH_SOURCE[0]}")
PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../.." && pwd)}
ACCOUNT=${ACCOUNT:-general}
PARTITION=${PARTITION:-gpu}
CONSTRAINT=${CONSTRAINT:-"ampere|adalovelace"}
GENERATION_GPUS=${GENERATION_GPUS:-gpu:1}
POST_GPUS=${POST_GPUS:-gpu:2}
LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
DREAM_ARRAY=${DREAM_ARRAY:-0-3%4}

export PROJECT_DIR

if [[ -z "${STAGE:-}" ]]; then
    mkdir -p "$LOG_DIR"
    COMMON=(--parsable --account="$ACCOUNT" --partition="$PARTITION"
            --constraint="$CONSTRAINT" --cpus-per-task=8 --kill-on-invalid-dep=yes)
    generation_job=$(sbatch "${COMMON[@]}" --array="$DREAM_ARRAY" --requeue --gres="$GENERATION_GPUS" \
        --mem=80G --time=24:00:00 --job-name=dream-controlled \
        --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err" \
        --export=ALL,STAGE=generate "$SCRIPT")
    generation_job=${generation_job%%;*}
    post_job=$(sbatch "${COMMON[@]}" --gres="$POST_GPUS" --mem=120G --time=24:00:00 \
        --dependency="afterok:$generation_job" --job-name=dream-controlled-post \
        --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
        --export=ALL,STAGE=post "$SCRIPT")
    post_job=${post_job%%;*}
    printf 'Controlled Dream generation array: %s (4 tasks, 4 GPUs)\n' "$generation_job"
    printf 'Controlled Dream post-processing: %s (afterok:%s)\n' "$post_job" "$generation_job"
    exit 0
fi

exec bash "$PROJECT_DIR/scripts/experiments/launchers/run_dream_controlled.sh" "$STAGE"
