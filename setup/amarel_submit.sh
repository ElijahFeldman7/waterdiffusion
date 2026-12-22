#!/bin/bash
set -euo pipefail
source "/scratch/ef594/waterdiffusion/scripts/experiments/amarel_env.sh"
exec sbatch --chdir="$ROOT" --output="$ROOT/runs/slurm_logs/%x-%A_%a.log" "$@"
