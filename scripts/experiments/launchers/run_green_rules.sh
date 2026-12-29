#!/bin/bash
#SBATCH --job-name=green-rules
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|adalovelace
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
# Green-rule pilot (see scripts/experiments/green_rules.py). From the project root:
#   sbatch scripts/experiments/launchers/run_green_rules.sh
# Task 0 also queues the scoring job, which starts when all 8 tasks have finished.
# Submitting again resumes. To queue only the scoring job:
#   STAGE=score sbatch --array=0 --gres=gpu:2 --mem=120G scripts/experiments/launchers/run_green_rules.sh
set -euo pipefail
BASE=${BASE:-/scratch/ef594/waterdiffusion-followup}
PYTHON=${PYTHON:-/scratch/ef594/scifact-cascade/env/bin/python}
STAGE=${STAGE:-generate}
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="$BASE/huggingface" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$BASE/deps:$PWD"

if [[ $STAGE == generate && ${SLURM_ARRAY_TASK_ID:-} == 0 ]]; then
    queued="runs/green_rules/score_job_$SLURM_ARRAY_JOB_ID"  # not queued twice after a requeue
    if [[ ! -s $queued ]]; then
        mkdir -p runs/green_rules
        if job=$(STAGE=score sbatch --parsable --export=ALL --array=0 --gres=gpu:2 --mem=120G --job-name=green-rules-score \
                --dependency="afterok:$SLURM_ARRAY_JOB_ID" --kill-on-invalid-dep=yes \
                scripts/experiments/launchers/run_green_rules.sh); then
            echo "$job" > "$queued"
            echo "Scoring job: $job"
        else
            echo "Could not queue the scoring job from this node. Queue it by hand (see the top of this script)." >&2
        fi
    fi
fi
exec "$PYTHON" -u -m scripts.experiments.green_rules "$STAGE"
