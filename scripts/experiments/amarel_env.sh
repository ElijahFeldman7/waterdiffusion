#!/bin/bash
# Pin the campaign date across stages.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ -z ${WATERDIFFUSION_RUN_DATE:-} && -n ${SLURM_JOB_ID:-} ]]; then
    submitted=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | grep '^SubmitTime=' | cut -c 12-21 || true)
    WATERDIFFUSION_RUN_DATE=${submitted:-$(date +%F)}
fi
export WATERDIFFUSION_RUN_DATE=${WATERDIFFUSION_RUN_DATE:-$(date +%F)}
RUN_ROOT="$ROOT/runs/$WATERDIFFUSION_RUN_DATE"
BASELINE_RUN_ROOT=${WATERDIFFUSION_BASELINE_RUN_ROOT:-"$ROOT/runs/2026-12-19"}
PYTHON="$ROOT/venv/bin/python"
export HF_HOME="$ROOT/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT" OMP_NUM_THREADS=4
mkdir -p "$RUN_ROOT" "$ROOT/runs/slurm_logs"
cd "$ROOT"
