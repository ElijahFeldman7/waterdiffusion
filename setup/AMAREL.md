# Amarel environment

The checkout is /scratch/ef594/waterdiffusion. Activate its environment with
source venv/bin/activate after changing into the checkout. Dream generation
uses the separately installed, pinned dream-deps directory automatically.

New campaigns use runs/YYYY-MM-DD. Set WATERDIFFUSION_RUN_DATE before submitting
to resume a particular date or preserve the date across multiple submissions.
The helper setup/amarel_submit.sh sets the campaign date and directs Slurm
output into runs/slurm_logs; the experiment controllers and runners use the
same layout. Historical inputs default to runs/2026-12-19, configurable with
WATERDIFFUSION_BASELINE_RUN_ROOT.

The Hugging Face cache is shared with the currently running experiments via
the huggingface symlink. Migration job 65733267 archives the existing campaign
and logs after the old controller and its child jobs exit.
