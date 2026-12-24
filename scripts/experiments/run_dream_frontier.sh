#!/bin/bash
set -euo pipefail
ROOT=/scratch/ef594/waterdiffusion-followup
PYTHON=/scratch/ef594/scifact-cascade/env/bin/python
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/deps:$ROOT/project" OMP_NUM_THREADS=4
cd "$ROOT/project"
stage=$1
shift
if [[ $stage == generate ]]; then
    export PYTHONPATH="$ROOT/dream-deps:$PYTHONPATH"
fi
exec "$PYTHON" -u -m scripts.experiments.dream_frontier "$stage" "$@"
