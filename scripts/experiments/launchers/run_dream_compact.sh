#!/bin/bash
set -euo pipefail
cd /scratch/ef594/waterdiffusion-followup/project
runner=scripts/experiments/launchers/run_heldout.sh
for ((shard=SLURM_ARRAY_TASK_ID; shard<32; shard+=4)); do
    bash "$runner" dream 300 0 test generate --num-shards 32 --shard "$shard"
done
