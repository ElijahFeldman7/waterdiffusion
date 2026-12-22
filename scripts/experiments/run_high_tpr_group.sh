#!/bin/bash
#SBATCH --output=/scratch/ef594/waterdiffusion/runs/slurm_logs/%x-%A_%a.log
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
temp=$1
stage=$2
runner=scripts/experiments/run_high_tpr.sh
for model in llada dream; do
    for steps in 100 300; do
        case "$stage" in
            dev-generate)
                bash "$runner" "$model" "$steps" "$temp" dev generate --num-shards 16 --worker-count 4
                ;;
            dev-select)
                bash "$runner" "$model" "$steps" "$temp" dev score
                bash "$runner" "$model" "$steps" "$temp" dev select
                bash "$runner" "$model" "$steps" "$temp" test prepare --num-shards 16
                ;;
            test-generate)
                bash "$runner" "$model" "$steps" "$temp" test generate --num-shards 16 --worker-count 4
                ;;
            test-report)
                bash "$runner" "$model" "$steps" "$temp" test score
                bash "$runner" "$model" "$steps" "$temp" test report
                ;;
        esac
    done
done
