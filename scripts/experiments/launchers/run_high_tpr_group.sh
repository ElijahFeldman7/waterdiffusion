#!/bin/bash
set -euo pipefail
cd /scratch/ef594/waterdiffusion-followup/project
temp=$1
stage=$2
runner=scripts/experiments/launchers/run_high_tpr.sh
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
