#!/bin/bash
# JOLT robustness on LLaDA-8B: four parallel one-GPU tasks, then the report.
#   bash scripts/experiments/launchers/run_robustness.sh prepare   # once, on a login node with internet
#   bash scripts/experiments/launchers/run_robustness.sh           # submit
# Resubmitting resumes. ROBUSTNESS_ARRAY=2 reruns only shard 2.
set -euo pipefail

BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
SHARDS=4
export HF_HOME="$BASE/huggingface" NLTK_DATA="$BASE/nltk_data" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
hub="$HF_HOME/hub"

if [[ -z "${STAGE:-}" ]]; then
    SCRIPT=$(realpath "${BASH_SOURCE[0]}")
    export PROJECT_DIR=${PROJECT_DIR:-$(cd "$(dirname "$SCRIPT")/../../.." && pwd)}
    if [[ ${1:-} == prepare ]]; then
        export PYTHONPATH="$BASE/deps"
        "$PYTHON" -c 'import nltk' 2>/dev/null ||
            "$PYTHON" -m pip install --target "$BASE/deps" --no-deps nltk regex joblib click tqdm
        "$PYTHON" -m nltk.downloader -d "$NLTK_DATA" wordnet omw-1.4
        exec "$PYTHON" -c 'from huggingface_hub import snapshot_download
for name in ("bert-large-uncased", "Qwen/Qwen2.5-7B-Instruct"):
    print(snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.safetensors"]))'
    fi
    # Fail here instead of after an hour of generation.
    for item in "$NLTK_DATA"/corpora/wordnet* "$hub/models--bert-large-uncased" "$hub/models--Qwen--Qwen2.5-7B-Instruct"; do
        if [[ ! -e $item ]]; then
            echo "Missing $item. Run first: bash $0 prepare" >&2
            exit 1
        fi
    done
    LOG_DIR=${LOG_DIR:-"$PROJECT_DIR/slurm_logs"}
    mkdir -p "$LOG_DIR"
    common=(--parsable --account="${ACCOUNT:-general}" --partition="${PARTITION:-gpu}"
            --constraint="${CONSTRAINT:-ampere|adalovelace}" --cpus-per-task=8 --requeue
            --open-mode=append --kill-on-invalid-dep=yes)
    attacks=$(sbatch "${common[@]}" --array="${ROBUSTNESS_ARRAY:-0-$((SHARDS - 1))}" --gres=gpu:1 \
        --mem=80G --time=12:00:00 --job-name=robustness \
        --output="$LOG_DIR/%x-%A_%a.out" --error="$LOG_DIR/%x-%A_%a.err" \
        --export=ALL,STAGE=run "$SCRIPT")
    attacks=${attacks%%;*}
    report=$(sbatch "${common[@]}" --dependency="afterok:$attacks" --gres="${REPORT_GPUS:-gpu:2}" \
        --mem=120G --time=4:00:00 --job-name=robustness-report \
        --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" \
        --export=ALL,STAGE=report "$SCRIPT")
    echo "Generation and attacks: $attacks"
    echo "Report: ${report%%;*} (after $attacks)"
    exit 0
fi

export HF_HUB_OFFLINE=1 PYTHONPATH="$BASE/deps:$PROJECT_DIR"
cd "$PROJECT_DIR"
exec "$PYTHON" -u -m scripts.experiments.robustness.jolt "$STAGE" --num-shards "$SHARDS"
