#!/bin/bash
# Run from the project checkout on Amarel. The controller submits the campaign
# progressively to respect the per-user Slurm submission limit.
set -euo pipefail
cd /scratch/ef594/waterdiffusion-followup/project
exec sbatch --parsable --account=general --partition=main --cpus-per-task=1 --mem=1G \
    --time=3-00:00:00 --requeue --job-name=heldout-controller \
    --output=../logs/heldout-controller-%j.log \
    --wrap="/scratch/ef594/scifact-cascade/env/bin/python -u scripts/experiments/queue_heldout.py $*"
