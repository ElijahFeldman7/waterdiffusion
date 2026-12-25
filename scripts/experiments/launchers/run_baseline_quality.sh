#!/bin/bash
# DLM-KGW at its published strength with the authors' filters, plus judge scores,
# GSM8K, repetition, many-key FPR and three watermark keys (LLaDA-8B, T=0.5).
#   bash scripts/experiments/launchers/run_baseline_quality.sh prepare   # once, on a login node with internet
#   bash scripts/experiments/launchers/run_baseline_quality.sh           # submit
#   bash scripts/experiments/launchers/run_baseline_quality.sh report    # rebuild the tables, no GPU
# Resubmitting resumes. MAX_GPUS=4 limits how many of the 8 shards run at once.
set -euo pipefail

BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
FOLLOWUP=${FOLLOWUP:-"$BASE/runs/followup"}
HELDOUT=${HELDOUT:-"$BASE/runs/heldout/llada-300-topk/test/T0.5"}
GSM8K=${GSM8K:-"$BASE/data/gsm8k_test.jsonl"}
JUDGE_MODEL=${JUDGE_MODEL:-Qwen/Qwen2.5-32B-Instruct}
SHARDS=8

# Slurm runs a copy of this script, so jobs take PROJECT_DIR from the submission.
if [[ -z "${STAGE:-}" ]]; then
    SCRIPT=$(realpath "${BASH_SOURCE[0]}")
    PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../../.." && pwd)}
fi
export BASE PYTHON FOLLOWUP HELDOUT GSM8K JUDGE_MODEL PROJECT_DIR
export HF_HOME="$BASE/huggingface" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PROJECT_DIR"
cd "$PROJECT_DIR"

run() {
    HF_HUB_OFFLINE=1 "$PYTHON" -u -m scripts.experiments.baseline_quality "$1" --num-shards "$SHARDS" \
        --followup "$FOLLOWUP" --heldout "$HELDOUT" --gsm8k "$GSM8K" --judge-model "$JUDGE_MODEL"
}

if [[ -n "${STAGE:-}" ]]; then
    run "$STAGE"
    if [[ $STAGE == score ]]; then run report; fi
    exit 0
fi

case "${1:-submit}" in
prepare)
    "$PYTHON" -c 'import pydantic' 2>/dev/null || "$PYTHON" -m pip install --target "$BASE/deps" pydantic
    mkdir -p "$(dirname "$GSM8K")"
    curl -fsSL -o "$GSM8K.tmp" \
        https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
    mv "$GSM8K.tmp" "$GSM8K"
    echo "GSM8K: $(wc -l <"$GSM8K") problems"
    exit 0 ;;
report)
    run report
    exit 0 ;;
submit) ;;
*)
    echo "Usage: $0 [prepare|report]" >&2
    exit 1 ;;
esac

# Fail here instead of after the jobs have queued.
for item in "$GSM8K" "$FOLLOWUP/splits.json" "$FOLLOWUP/settings.json"; do
    if [[ ! -e $item ]]; then
        echo "Missing $item (for GSM8K, run first: bash $0 prepare)" >&2
        exit 1
    fi
done
if ! "$PYTHON" -c 'import pydantic' 2>/dev/null; then
    echo "Missing pydantic. Run first: bash $0 prepare" >&2
    exit 1
fi
for folder in "$FOLLOWUP/quality/dev/T0.5" "$FOLLOWUP/calibration/calibration/T0.5"; do
    if ! compgen -G "$folder/gen_shard_*.jsonl" >/dev/null; then
        echo "No earlier responses in $folder. Set FOLLOWUP=/path/to/runs/followup to reuse them," >&2
        echo "or ALLOW_REGENERATE=1 to generate them again." >&2
        [[ -n "${ALLOW_REGENERATE:-}" ]] || exit 1
    fi
done

LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
mkdir -p "$LOG_DIR"
common=(--parsable --account="${ACCOUNT:-general}" --partition="${PARTITION:-gpu}"
        --constraint="${CONSTRAINT:-ampere|adalovelace}" --cpus-per-task=4 --requeue
        --open-mode=append --kill-on-invalid-dep=yes)
generate=$(sbatch "${common[@]}" --array="0-$((SHARDS - 1))%${MAX_GPUS:-$SHARDS}" --gres=gpu:1 --mem=48G \
    --time=24:00:00 --job-name=baseline-generate \
    --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err" --export=ALL,STAGE=generate "$SCRIPT")
generate=${generate%%;*}
score=$(sbatch "${common[@]}" --dependency="afterok:$generate" --gres="${SCORE_GPUS:-gpu:2}" --mem=120G \
    --time=12:00:00 --job-name=baseline-score \
    --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" --export=ALL,STAGE=score "$SCRIPT")
echo "Generate $generate -> score and report ${score%%;*}"
echo "Results: $PROJECT_DIR/runs/baseline_quality/*.csv"
