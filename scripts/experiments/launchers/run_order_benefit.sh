#!/bin/bash
#   bash scripts/experiments/launchers/run_order_benefit.sh
set -euo pipefail

BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
SHARDS=8

if [[ -z "${STAGE:-}" ]]; then
    SCRIPT=$(realpath "${BASH_SOURCE[0]}")
    export PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../../.." && pwd)}
    export REUSE=${REUSE:-"$BASE/runs/followup/quality/dev/T0.5"}
    if [[ ! -f "$PROJECT_DIR/runs/followup/splits.json" ]]; then
        echo "Missing $PROJECT_DIR/runs/followup/splits.json" >&2
        exit 1
    fi
    if ! compgen -G "$REUSE/gen_shard_*.jsonl" >/dev/null; then
        echo "No earlier 300-step responses in $REUSE; they will be regenerated (about 25 more GPU hours)." >&2
        echo "Set REUSE=/path/to/quality/dev/T0.5 to reuse them, or ALLOW_REGENERATE=1 to continue." >&2
        [[ -n "${ALLOW_REGENERATE:-}" ]] || exit 1
    fi
    LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
    mkdir -p "$LOG_DIR"
    common=(--parsable --account="${ACCOUNT:-general}" --partition="${PARTITION:-gpu}"
            --cpus-per-task=4 --requeue --open-mode=append --kill-on-invalid-dep=yes)

    # submit <stage> <dependency or ""> <sbatch options...>
    submit() {
        local stage=$1 after=$2 job
        shift 2
        if [[ -n $after ]]; then set -- "$@" --dependency="afterok:$after"; fi
        job=$(sbatch "${common[@]}" "$@" --job-name="order-$stage" --export=ALL,STAGE="$stage" "$SCRIPT")
        echo "${job%%;*}"
    }
    generate=(--constraint="${CONSTRAINT:-ampere|adalovelace}" --gres=gpu:1 --mem=48G --time=24:00:00
              --array="0-$((SHARDS - 1))%${MAX_GPUS:-$SHARDS}"
              --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err")
    score=(--constraint="${CONSTRAINT:-ampere|adalovelace}" --gres="${SCORE_GPUS:-gpu:2}" --mem=120G --time=12:00:00
           --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err")
    sweep=$(submit sweep "" "${generate[@]}")
    lock=$(submit lock "$sweep" "${score[@]}")
    test=$(submit test "$lock" "${generate[@]}")
    report=$(submit report "$test" "${score[@]}")
    echo "Sweep $sweep -> lock $lock -> test $test -> report $report"
    exit 0
fi

export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PROJECT_DIR"
cd "$PROJECT_DIR"
exec "$PYTHON" -u -m scripts.experiments.order_benefit "$STAGE" --num-shards "$SHARDS" --reuse "$REUSE"
