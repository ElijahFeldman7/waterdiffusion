#!/bin/bash
set -euo pipefail
ROOT=/scratch/ef594/waterdiffusion-followup
PYTHON=/scratch/ef594/scifact-cascade/env/bin/python
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/deps:$ROOT/project" OMP_NUM_THREADS=4
cd "$ROOT/project"
model=$1; steps=$2; temp=$3; cohort=$4; stage=$5; shift 5
previous="$ROOT/runs/heldout/$model-$steps-topk"
calibration="$previous/calibration"
if [[ $model == dream ]]; then
    model_id=Dream-org/Dream-v0-Instruct-7B
    revision=cafd9f3a3442d87c6d976a6f2c9d039e46a421be
    if [[ $stage == generate ]]; then export PYTHONPATH="$ROOT/dream-deps:$PYTHONPATH"; fi
else
    model_id=GSAI-ML/LLaDA-8B-Instruct
    revision=$(<"$ROOT/llada_revision.txt")
    if [[ $steps == 300 ]]; then calibration="$ROOT/runs/followup/calibration/calibration"; fi
fi
exec "$PYTHON" -u -m scripts.experiments.high_tpr "$stage" --model "$model_id" --revision "$revision" \
    --root "$ROOT/runs/high_tpr/$model-$steps-topk" --previous "$previous" --steps "$steps" --temp "$temp" \
    --cohort "$cohort" --split-source "$ROOT/runs/followup/splits.json" --calibration-source "$calibration" "$@"
