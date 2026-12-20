#!/bin/bash
set -euo pipefail
ROOT=${ROOT:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
export HF_HOME="$ROOT/huggingface"
export PIP_CACHE_DIR="$ROOT/pip-cache"
export PYTHONPATH="$ROOT/deps:$ROOT/project${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$ROOT/deps" "$ROOT/runs" "$ROOT/logs"
cd "$ROOT/project"

stage=$1
shift
if [[ "$stage" == prepare ]]; then
    "$PYTHON" -m pip install --target "$ROOT/deps" --no-deps \
        'pandas>=2.2,<3' 'matplotlib>=3.9,<4' 'accelerate>=1,<2' rapidfuzz nltk \
        python-dateutil pytz tzdata contourpy cycler fonttools kiwisolver pyparsing pillow
    "$PYTHON" -c 'from huggingface_hub import snapshot_download; from pathlib import Path; import os; p=Path(snapshot_download("GSAI-ML/LLaDA-8B-Instruct", allow_patterns=["*.json", "*.py", "*.safetensors", "*.model"], max_workers=4)); Path(os.environ["HF_HOME"]).parent.joinpath("llada_revision.txt").write_text(p.name + "\n")'
    exit
fi
if [[ "$stage" == prepare-ppl ]]; then
    "$PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-32B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"], max_workers=4)'
    exit
fi

revision=$(<"$ROOT/llada_revision.txt")
if [[ "$stage" == probe ]]; then
    export HF_HUB_OFFLINE=1
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    exec "$PYTHON" -m scripts.experiments.throughput --root "$ROOT/runs/probe-${SLURM_JOB_ID:-local}" --revision "$revision" "$@"
fi
if [[ "$stage" == campaign ]]; then
    task=${SLURM_ARRAY_TASK_ID:?Submit campaign as an array from 0 to 103}
    if (( task < 32 )); then
        set -- run --shard "$task" --num-shards 32 "$@"
        stage=temperature
    elif (( task < 64 )); then
        set -- dev --temperature 0.5 --shard "$((task - 32))" --num-shards 32 "$@"
        stage=quality
    elif (( task < 96 )); then
        set -- dev --temperature 0 --shard "$((task - 64))" --num-shards 32 "$@"
        stage=quality
    elif (( task < 104 )); then
        set -- generate --temperature 0.5 --shard "$((task - 96))" --num-shards 8 "$@"
        stage=scheduler
    else
        echo "Invalid campaign task index: $task" >&2
        exit 1
    fi
fi
exec "$PYTHON" -m "scripts.experiments.$stage" --root "$ROOT/runs/followup" --revision "$revision" "$@"
