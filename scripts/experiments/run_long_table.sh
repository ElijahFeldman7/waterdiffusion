#!/bin/bash
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --constraint=adalovelace
#SBATCH --exclude=gpuk004
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
base=/scratch/ef594/waterdiffusion-followup
python_bin=/scratch/ef594/scifact-cascade/env/bin/python
export HF_HOME="$base/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$base/deps:$PWD"
libs=$PYTHONPATH
case "$1" in
    dream)
        model=Dream-org/Dream-v0-Instruct-7B
        revision=cafd9f3a3442d87c6d976a6f2c9d039e46a421be
        libs="$base/dream-deps:$libs" ;;
    llada)
        model=GSAI-ML/LLaDA-8B-Instruct
        revision=$(<"$base/llada_revision.txt") ;;
    *) exit 2 ;;
esac
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?}"
[[ ${#devices[@]} == 2 ]]
command_args=("$python_bin" -u -m scripts.experiments.long_table --model "$model" --revision "$revision" --root "runs/long_table_256/$1")
for stage in pilot dev test; do
    pids=()
    for i in 0 1; do
        CUDA_VISIBLE_DEVICES="${devices[i]}" PYTHONPATH="$libs" "${command_args[@]}" "$stage" --shard "$i" --num-shards 2 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 )) || exit 1
    if [[ $stage == pilot ]]; then continue; fi
    if [[ $stage == dev ]]; then
        "${command_args[@]}" select
    else
        "${command_args[@]}" report
    fi
done
