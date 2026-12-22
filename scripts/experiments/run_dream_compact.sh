#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
runner=scripts/experiments/run_heldout.sh
for ((shard=SLURM_ARRAY_TASK_ID; shard<32; shard+=4)); do
    bash "$runner" dream 300 0 test generate --num-shards 32 --shard "$shard"
done
