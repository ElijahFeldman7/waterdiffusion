# scripts

| Path | Contents |
| --- | --- |
| `benchmark.py` | WaterBench generation, PPL and detection (imported as `scripts.benchmark`) |
| `experiments/` | Follow-up, held-out, Dream and frontier experiments (see its README); shell launchers in `experiments/launchers/` |
| `theoretical/` | Theory-validation campaign (own README) |
| `graphs/` | Paper figure and table builders; `outputs/` holds generated PDFs, `archive/` older plots |
| `bash/` | Current Slurm launchers (`run_followup.sh`, `run_token_jolt_sweep.sh`, `run_joint_compare*.sh`, `run_dream_controlled.sh`, `run_amarel.sh`) |
| `bash/legacy/` | Early eval and Zurich-baseline launchers that call `scripts/old/` modules |
| `modal/` | Modal-cloud robustness campaign (`modal_robustness.py`) |
| `old/` | Superseded first-generation scripts, kept for provenance |
