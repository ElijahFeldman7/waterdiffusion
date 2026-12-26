#!/bin/bash
# All revision experiments, from one command (see scripts/experiments/revision.py).
#   bash scripts/experiments/launchers/run_revision.sh          # check, rescore, submit everything
#   bash scripts/experiments/launchers/run_revision.sh check    # only check that the inputs exist
#   bash scripts/experiments/launchers/run_revision.sh report   # tables finished so far, no GPU
# Running it again resumes. MAX_GPUS=4 limits each of the job arrays to 4 GPUs.
# ONLY=gsm8k (or core, dream) submits just that part.
set -euo pipefail

BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
SHARDS=8

if [[ -z "${STAGE:-}" ]]; then
    SCRIPT=$(realpath "${BASH_SOURCE[0]}")
    PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../../.." && pwd)}
fi
RUNS=${RUNS:-"$PROJECT_DIR/runs"}
FOLLOWUP=${FOLLOWUP:-"$BASE/runs/followup"}
HELDOUT=${HELDOUT:-"$BASE/runs/heldout/llada-300-topk/test/T0.5"}
GSM8K=${GSM8K:-"$BASE/data/gsm8k_test.jsonl"}
export BASE PYTHON PROJECT_DIR RUNS FOLLOWUP HELDOUT GSM8K
export HF_HOME="$BASE/huggingface" NLTK_DATA="$BASE/nltk_data" HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONPATH="$BASE/deps:$PROJECT_DIR"
if [[ ${STAGE:-} == dream ]]; then export PYTHONPATH="$BASE/dream-deps:$PYTHONPATH"; fi
cd "$PROJECT_DIR"

run() {
    "$PYTHON" -u -m scripts.experiments.revision "$1" --num-shards "$SHARDS" --root "$RUNS/revision" \
        --followup "$FOLLOWUP" --heldout "$HELDOUT" --gsm8k "$GSM8K" --baseline "$RUNS/baseline_quality" \
        --order "$RUNS/order_benefit" --robustness "$RUNS/robustness_jolt" --search "$RUNS" "$BASE/runs"
}

if [[ -n "${STAGE:-}" ]]; then
    run "$STAGE"
    exit 0
fi

case "${1:-submit}" in
report) run report; exit 0 ;;
submit | check) ;;
*) echo "Usage: $0 [check|report]" >&2; exit 1 ;;
esac

# Report every missing input here instead of after the jobs have queued.
missing=0
need() {
    if ! compgen -G "$1" >/dev/null; then
        echo "Missing $1  ($2)" >&2
        missing=1
    fi
}
hub="$HF_HOME/hub"
need "$GSM8K" "bash scripts/experiments/launchers/run_baseline_quality.sh prepare"
need "$FOLLOWUP/splits.json" "set FOLLOWUP=/path/to/runs/followup"
need "$HELDOUT/gen_shard_*.jsonl" "set HELDOUT=/path/to/llada-300-topk/test/T0.5"
need "$HELDOUT/ppl_*.jsonl" "perplexity of the held-out run"
need "$HELDOUT/summary.csv" "summary of the held-out run"
need "$(dirname "$(dirname "$HELDOUT")")/splits.json" "prompts of the held-out run"
for folder in baseline_quality/gsm8k baseline_quality/key0 baseline_quality/calibration order_benefit/steps100/dev \
    order_benefit/steps100/calibration robustness_jolt/eval robustness_jolt/calibration; do
    need "$RUNS/$folder/gen_shard_*.jsonl" "set RUNS=/path/to/runs with the earlier raw responses"
done
need "$RUNS/order_benefit/steps100/dev/ppl_*.jsonl" "perplexity of the 100-step sweep"
need "$RUNS/baseline_quality/key0/ppl_*.jsonl" "perplexity of the baseline run"
need "$RUNS/robustness_jolt/eval/ppl_*.jsonl" "perplexity of the robustness run"
need "$RUNS/robustness_jolt/attacks/shard_*.jsonl" "JOLT attack results"
need "$NLTK_DATA/corpora/wordnet*" "bash scripts/experiments/launchers/run_robustness.sh prepare"
for model in GSAI-ML--LLaDA-8B-Instruct Dream-org--Dream-v0-Instruct-7B Qwen--Qwen2.5-32B-Instruct \
    Qwen--Qwen2.5-7B-Instruct bert-large-uncased; do
    need "$hub/models--$model" "model weights"
done
need "$BASE/dream-deps" "packages for Dream"
if ((missing)); then exit 1; fi
echo "All inputs found."
if [[ ${1:-} == check ]]; then exit 0; fi

mkdir -p "$RUNS/revision"
if [[ ! -f "$RUNS/revision/rescored_p01.csv" ]]; then
    echo "Rescoring saved responses (CPU)..."
    run rescore 2>&1 | tee "$RUNS/revision/rescore.log" || echo "Rescoring failed; see $RUNS/revision/rescore.log. Submitting the rest." >&2
fi

LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
mkdir -p "$LOG_DIR"
common=(--parsable --account="${ACCOUNT:-general}" --partition="${PARTITION:-gpu}"
        --constraint="${CONSTRAINT:-ampere|adalovelace}" --cpus-per-task=4 --requeue
        --open-mode=append --kill-on-invalid-dep=yes)
array=(--array="0-$((SHARDS - 1))%${MAX_GPUS:-$SHARDS}" --gres=gpu:1 --mem=80G --time=24:00:00
       --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err")
score=(--gres="${SCORE_GPUS:-gpu:2}" --mem=120G --time=24:00:00
       --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err")

# submit <stage> <job to wait for, or ""> <sbatch options...>
submit() {
    local stage=$1 after=$2 job
    shift 2
    if [[ -n $after ]]; then set -- "$@" --dependency="afterok:$after"; fi
    job=$(sbatch "${common[@]}" "$@" --job-name="rev-$stage" --export=ALL,STAGE="$stage" "$SCRIPT")
    echo "${job%%;*}"
}
part() { [[ -z "${ONLY:-}" || $ONLY == "$1" ]]; }

# Separate chains, so that a failure in one does not cancel the others. GSM8K goes first.
if part gsm8k; then
    gsm8k=$(submit gsm8k "" "${array[@]}")
    echo "GSM8K:       $gsm8k"
fi
if part core; then
    core=$(submit core "" "${array[@]}" --nice=100)
    lock=$(submit lock "$core" "${score[@]}")
    followup=$(submit followup "$lock" "${array[@]}")
    final=$(submit final "$followup" "${score[@]}")
    echo "Main chain:  core $core -> lock $lock -> followup $followup -> final $final"
fi
if part dream; then
    dream=$(submit dream "" "${array[@]}" --nice=200)
    post=$(submit dream-post "$dream" "${score[@]}")
    echo "Dream:       $dream -> $post"
fi
echo "Tables so far: bash scripts/experiments/launchers/run_revision.sh report"
