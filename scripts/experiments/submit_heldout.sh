#!/bin/bash
# Run from the project checkout on Amarel. The controller submits the campaign
# progressively to respect the per-user Slurm submission limit.
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
exec sbatch --parsable --account=general --partition=main --cpus-per-task=1 --mem=1G \
    --time=3-00:00:00 --requeue --job-name=heldout-controller \
    --output="$ROOT/runs/slurm_logs/heldout-controller-%j.log" \
    --wrap="$PYTHON -u scripts/experiments/queue_heldout.py $*"
