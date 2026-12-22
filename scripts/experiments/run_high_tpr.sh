#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
model=$1; steps=$2; temp=$3; cohort=$4; stage=$5; shift 5
previous="$RUN_ROOT/heldout/$model-$steps-topk"
if [[ ! -d "$previous" ]]; then previous="$BASELINE_RUN_ROOT/heldout/$model-$steps-topk"; fi
calibration="$previous/calibration"
if [[ $model == dream ]]; then
    model_id=Dream-org/Dream-v0-Instruct-7B
    revision=cafd9f3a3442d87c6d976a6f2c9d039e46a421be
    if [[ $stage == generate ]]; then export PYTHONPATH="$ROOT/dream-deps:$PYTHONPATH"; fi
else
    model_id=GSAI-ML/LLaDA-8B-Instruct
    revision=$(<"$ROOT/llada_revision.txt")
    if [[ $steps == 300 ]]; then calibration="$BASELINE_RUN_ROOT/followup/calibration/calibration"; fi
fi
exec "$PYTHON" -u -m scripts.experiments.high_tpr "$stage" --model "$model_id" --revision "$revision" \
    --root "$RUN_ROOT/high_tpr/$model-$steps-topk" --previous "$previous" --steps "$steps" --temp "$temp" \
    --cohort "$cohort" --split-source "$BASELINE_RUN_ROOT/followup/splits.json" --calibration-source "$calibration" "$@"
