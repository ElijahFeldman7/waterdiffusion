#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
root="$ROOT"
python_bin=${FRONTIER_PYTHON:-$PYTHON}
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
base_libs="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH="$base_libs" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
stage=$1
temp=$2
shift 2
if [[ $stage == cache ]]; then
    export HF_HUB_OFFLINE=0
    exec "$python_bin" -c 'from huggingface_hub import snapshot_download
from scripts.experiments.attacks import INSTRUCTION_MODEL
print(snapshot_download(INSTRUCTION_MODEL, allow_patterns=["*.json","*.safetensors","*.txt","*.model"]))'
fi
for condition in "$@"; do
    model=${condition%-*}
    steps=${condition#*-}
    previous="$RUN_ROOT/heldout/$condition-topk"
    if [[ ! -d "$previous" ]]; then previous="$BASELINE_RUN_ROOT/heldout/$condition-topk"; fi
    calibration="$previous/calibration"
    libs="$base_libs"
    if [[ $model == dream ]]; then
        model_id=Dream-org/Dream-v0-Instruct-7B
        revision=cafd9f3a3442d87c6d976a6f2c9d039e46a421be
        case "$stage" in
            calibrate|grid|refine|test|bench|edit|paraphrase) libs="${DREAM_DEPS:-$root/dream-deps}:$libs" ;;
        esac
    else
        model_id=GSAI-ML/LLaDA-8B-Instruct
        revision=${LLADA_REVISION:-08b83a6feb34df1a6011b80c3c00c7563e963b07}
        if [[ $steps == 300 ]]; then calibration="$BASELINE_RUN_ROOT/followup/calibration/calibration"; fi
    fi
    export PYTHONPATH="$libs"
    flags=(--shard "${WORKER_ID:-${SLURM_ARRAY_TASK_ID:-0}}" --num-shards "${WORKERS:-${SLURM_ARRAY_TASK_COUNT:-1}}" --model "$model_id" --revision "$revision" --steps "$steps" --temp "$temp"
           --root "$RUN_ROOT/frontier/$condition-topk" --previous "$previous"
           --split-source "$BASELINE_RUN_ROOT/followup/splits.json" --calibration-source "$calibration")
    if [[ $stage == ratings ]]; then flags+=(--ratings "${RATINGS:?provide a completed sheet}"); fi
    "$python_bin" -u -m scripts.experiments.frontier "$stage" "${flags[@]}"
done
