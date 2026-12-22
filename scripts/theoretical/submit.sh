#!/bin/bash
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
batch=(sbatch --parsable --account=general --cpus-per-task=4 --kill-on-invalid-dep=yes
       --output="$ROOT/runs/slurm_logs/theory-%x-%A_%a.log")
gpu=(--partition=gpu '--constraint=ampere|adalovelace' --gres=gpu:1 --mem=24G)
run=scripts/theoretical/run.sh
check=${1:-}
if [[ -z "$check" ]]; then
    check=$("${batch[@]}" "${gpu[@]}" --time=00:15:00 --job-name=check "$run" check)
fi
echo "check $check"
array=$("${batch[@]}" "${gpu[@]}" --time=36:00:00 --requeue --array=0-15 \
        --dependency="afterok:$check" --job-name=generate "$run" array)
echo "generation $array"
"${batch[@]}" --partition=gpu --constraint=adalovelace --gres=gpu:2 --mem=48G \
    --time=06:00:00 --dependency="afterok:$array" --job-name=finish "$run" finish
