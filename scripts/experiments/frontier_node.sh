#!/usr/bin/env bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
# Run on a single allocated node. Each worker sees exactly one assigned GPU.
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
runner=scripts/experiments/run_frontier.sh
group=${1:?initial, main, mechanism, edits, or rewrite}
temp=${2:-0.5}
shift "$(( $# >= 2 ? 2 : 1 ))"
conditions=("$@")
if (( ${#conditions[@]} == 0 )); then conditions=(llada-300 dream-300 llada-100 dream-100); fi
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the allocated GPUs}"
case "$group" in
    initial) stages=(calibrate grid grid-score) ;;
    main) stages=(plan refine lock test report) ;;
    mechanism) stages=(bench variance diagnostics) ;;
    edits) stages=(edit edits-report) ;;
    rewrite) stages=(paraphrase paraphrase-report) ;;
    *) exit 2 ;;
esac
for stage in "${stages[@]}"; do
    case "$stage" in
        calibrate|grid|refine|test|bench|variance|edit|paraphrase)
            pids=()
            for i in "${!devices[@]}"; do
                CUDA_VISIBLE_DEVICES="${devices[i]}" WORKERS="${#devices[@]}" WORKER_ID="$i" \
                    bash "$runner" "$stage" "$temp" "${conditions[@]}" &
                pids+=("$!")
            done
            failed=0
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            if (( failed )); then exit 1; fi ;;
        *) WORKERS=1 WORKER_ID=0 bash "$runner" "$stage" "$temp" "${conditions[@]}" ;;
    esac
done
