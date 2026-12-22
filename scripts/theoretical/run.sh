#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
stage=$1
shift
if [[ $stage == check ]]; then
    "$PYTHON" -m scripts.theoretical.check
    exit
fi
run_stage() {
    "$PYTHON" -u -m scripts.theoretical.campaign --root "$RUN_ROOT/theoretical" \
        --revision "$(<"$ROOT/llada_revision.txt")" "$@"
}
case "$stage" in
    array)
        run_stage all --shard "${SLURM_ARRAY_TASK_ID:?}" --num-shards 16
        ;;
    finish)
        run_stage score
        run_stage report
        ;;
    *)
        run_stage "$stage" "$@"
        ;;
esac
