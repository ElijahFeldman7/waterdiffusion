# Held-out WaterBench and Dream transfer

`heldout.py` uses the original follow-up split manifest. It takes the first 500 eligible test prompts after excluding exact prompt-text matches with the original 600-prompt sweep and the follow-up development, pilot and calibration sets. The 100 Dream development prompts and 400 calibration prompts come from the previously frozen disjoint split. The same test prompts are shared across models and decoding budgets. All 500 come from AlpacaFarm because the legacy sweep exhausted the other two WaterBench task sources; this introduces a task-distribution shift relative to development.

## LLaDA

The 300-step campaign uses `common.Generator` and the original deterministic decoder, pinned to the same LLaDA revision as the development run. Token-only JOLT uses the original Zurich token tilt with confidence remasking. The matched random-remasking DLM-KGW point is δ=5, verified against the saved development summary. The frozen operating points are in `LLADA_POINTS`. The existing 400-sample LLaDA calibration is reused for the 300-step campaign. The 100-step campaign recalibrates independently and evaluates the compatible token and joint methods. Native dgMARK uses one commitment per forward pass and is evaluated at 300 steps.

At 100 steps, LLaDA retains its 25-token blocks. The 100 forward passes are distributed across twelve blocks, and the commit counts within each block sum to its length. This preserves the original token tilt, confidence scale, and deterministic energy-based ranking.

## Dream

The model is `Dream-org/Dream-v0-Instruct-7B` at revision `cafd9f3a3442d87c6d976a6f2c9d039e46a421be`. Dream generation uses the model's full-sequence masked canvas, shifted logits, and native linear time grid with epsilon 0.001. Each step commits the integer number of currently masked positions prescribed by Dream's `maskgit_plus` schedule. The final step commits all remaining masks.

The original temperature-normalized JOLT token tilt is applied to the aligned logits before sampling. At positive temperature, Gumbel-max samples the proposal from the temperature-scaled logits. The scheduler uses the log probability of the sampled proposal under that distribution, plus λ times the original order gain. Taking the log preserves Dream's confidence-only ranking. The scheduler adds no random noise. At temperature zero, token proposals use argmax and beliefs use temperature one. The tokenizer defines the green-list vocabulary; model padding logits and mask proposals are excluded, while EOS remains available. Responses are truncated at the first EOS, padding, chat-end, or mask token. Detection uses an independent calibration for each temperature and decoding budget.

The initial development stage evaluates the nine transfer configurations. The 20-point grid executes only if the transfer stage cannot find matched token/joint pairs in all three quality regions. Selection uses development reports only, with a maximum within-pair Δlog PPL difference of 0.025 and a maximum distance of 0.05 from the nominal quality target. Unmatched regions are reported explicitly. The frozen test includes the transfer configurations, applicable LLaDA operating points, and any matched Dream-selected pairs. The lock is written before any Dream test generation.

The default multi-commit policy ranks all candidates at once. `--commit-policy sequential` selects one at a time, updating the order gains of still-masked adjacent candidates after each provisional commitment. This includes the adjacent-commit interaction in the factorized energy without another model forward pass. The optional sequential policy is implemented for subsequent controlled ablations; the main campaign uses top-k.

## Cluster

`run_heldout.sh` invokes the campaign worker. `submit_heldout.sh` starts the resumable `queue_heldout.py` Slurm controller, which records submitted job IDs under `runs/heldout/submissions.json` and waits for per-user job slots when the submission quota is reached. The download job installs Dream's pinned Transformers/tokenizers versions in a separate dependency directory and caches its pinned weights. GPU smoke checks gate the Dream campaigns. Independent shards write separate generation files. Qwen2.5-32B-Instruct scoring follows completed generation, and reporting follows scoring and calibration.

Cluster results are under `/scratch/ef594/waterdiffusion-followup/runs/heldout/`. Each model/budget/policy directory stores its split, settings, checkpoint, per-temperature outputs, PPL scores, summary and paired comparisons.

Dream native generation reference: https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/blob/cafd9f3a3442d87c6d976a6f2c9d039e46a421be/generation_utils.py
