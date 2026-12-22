#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
model=$1
shift
if [[ $model == download-dream ]]; then
    export HF_HUB_OFFLINE=0
    "$PYTHON" -m pip install --target "$ROOT/dream-deps" --no-deps transformers==4.46.2 tokenizers==0.20.3
    exec "$PYTHON" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Dream-org/Dream-v0-Instruct-7B", revision="cafd9f3a3442d87c6d976a6f2c9d039e46a421be", allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "*.model"]))'
fi
steps=$1
shift
temp=$1
shift
cohort=$1
shift
stage=$1
shift
if [[ $model == dream ]]; then
    model_id=Dream-org/Dream-v0-Instruct-7B
    revision=cafd9f3a3442d87c6d976a6f2c9d039e46a421be
    if [[ $stage == generate || $stage == refine || $stage == check ]]; then
        export PYTHONPATH="$ROOT/dream-deps:$PYTHONPATH"
    fi
else
    model_id=GSAI-ML/LLaDA-8B-Instruct
    revision=$(<"$ROOT/llada_revision.txt")
fi
policy=${COMMIT_POLICY:-topk}
out="$RUN_ROOT/heldout/$model-$steps-$policy"
extra=()
if [[ $model == llada && $steps == 300 ]]; then
    extra+=(--calibration-source "$BASELINE_RUN_ROOT/followup/calibration/calibration")
fi
exec "$PYTHON" -u -m scripts.experiments.heldout "$stage" --model "$model_id" --revision "$revision" \
    --root "$out" --split-source "$BASELINE_RUN_ROOT/followup/splits.json" --steps "$steps" --temp "$temp" \
    --cohort "$cohort" --commit-policy "$policy" "${extra[@]}" "$@"
