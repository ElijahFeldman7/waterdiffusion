#!/bin/bash
#SBATCH --job-name=water-followup
#SBATCH --output=runs/slurm_logs/%x-%A_%a.out
#SBATCH --error=runs/slurm_logs/%x-%A_%a.err
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --time=72:00:00

set -e
module load hosts/hopper gnu/12.3.0
module load cuda/12.4.0
module load python/3.12.1-33

BASE_DIR=${BASE_DIR:-/scratch/efeldma5/waterdiffusion}
PROJECT_DIR=${PROJECT_DIR:-${BASE_DIR}/waterdiffusion}
VENV=${VENV:-${BASE_DIR}/dlmvenv}
source "${VENV}/bin/activate"
export PYTHONNOUSERSITE=1
cd "$PROJECT_DIR"

experiment=$1
shift
exec python3 -m "scripts.experiments.${experiment}" "$@"
