# WaterBench follow-up experiments

## Layout

Python entry points stay flat so `python -m scripts.experiments.<name>` keeps working. Shell launchers live in `launchers/`.

| Area | Modules |
| --- | --- |
| Shared code | `common` (generation, PPL, detection, bootstrap), `decoding`, `parallel_decode` (JOLT decoders incl. Dream), `replay` |
| Follow-up experiments 1-4 | `temperature`, `quality`, `scheduler`, `robustness` (`local_edits` and `paraphrasing` are entry shims) |
| Held-out and high-TPR campaigns | `heldout`, `high_tpr`, `continuous_strength`, `long_table`, `recalibrate_long_qa` |
| Order channel vs. confidence remasking | `order_benefit` (100 and 300 steps, `launchers/run_order_benefit.sh`) |
| Operating-point study | `frontier`, `frontier_diagnostics`, `ppl_campaign`, `throughput`, `attacks` (see `FRONTIER.md`) |
| Paper revision: GSM8K causes, held-out and Dream checks, matched robustness, JOLT vs. JOLT-token at equal TPR | `revision` (everything: `launchers/run_revision.sh`) |
| Published DLM-KGW strength, filters, judge, GSM8K, keys | `baseline_quality` (`launchers/run_baseline_quality.sh`) |
| Dream-7B runs | `dream_run` (current AlpacaFarm sweep, `launchers/run_dream_experiment.sh`), `dream_short`, `dream_frontier`, `dream_controlled` |
| Slurm helpers | `queue_heldout`, `queue_high_tpr`, `submit_frontier` |
| Shell launchers | `launchers/run_*.sh`, `launchers/frontier_node.sh`, `launchers/submit_heldout.sh` |

Run the modules from the repository root in the existing LLaDA environment. The robustness stages additionally need RapidFuzz for exact word/token edit distances and the NLTK WordNet corpus for context-aware substitutions.

```bash
python -m pip install rapidfuzz
python -m nltk.downloader wordnet
```

All experiments share `runs/followup/settings.json`, `splits.json`, the generation checkpoint revision (when available), and independent unwatermarked calibration generations. Use the same global options on every stage in a run. The default is LLaDA-8B-Instruct, 300 response tokens, 300 steps, blocks of 25, the previous WaterBench templates, and the existing Qwen2.5-32B PPL scorer. Pass `--revision SHA` to explicitly pin the generation checkpoint.

The pilot uses 80 of the 200 development prompts. The calibration and held-out sets use 400 and 600 disjoint prompts. By default the held-out set excludes the 600 prompts in the previous greedy sweep. The original three WaterBench files contain only 605 remaining prompts, all from AlpacaFarm, so this introduces a task-distribution shift relative to development. For a mixed-task split use `--no-legacy-free-test` on every stage and a separate `--root`. The held-out report flags historical prompt overlap and includes paired comparisons on the previously unseen subset.

### Experiment 1: temperature

```bash
python -m scripts.experiments.temperature calibrate
python -m scripts.experiments.temperature generate
python -m scripts.experiments.temperature ppl
python -m scripts.experiments.temperature report
```

The pilot runs T = 0, 0.3, 0.5, 0.7 with delta 2 and lambda 1. Both Zurich token terms are always enabled. `zurich:delta=2,random=1` uses the published LLaDA random-remasking policy and `zurich:delta=2` uses the confidence-remasking token-only control. Both use the same normalized token tilt as joint: at nonzero T the raw-logit delta is multiplied by T before Gumbel-max sampling, and greedy keeps the raw delta and computes energy at T=1. Native dgMARK runs the base parity scheduler with Gumbel-max proposals and, at sampled temperatures, its additional published top-3 multinomial proposal procedure.

`temperature/summary.csv`, `paired.csv`, and `temperature.png` contain the quality costs, independently calibrated TPR/FPR, paired detector-score differences, and the counterfactual replacement rates. The replacement diagnostic compares confidence and order selection on the same current state and proposals of each order/joint trajectory. Experiment 3 additionally replays both schedulers on confidence-only trajectories.

### Experiment 2: quality matching

```bash
python -m scripts.experiments.quality calibrate    # resumes calibration from Experiment 1
python -m scripts.experiments.quality dev
python -m scripts.experiments.quality ppl-dev
python -m scripts.experiments.quality plan
python -m scripts.experiments.quality refine       # optional planned interpolants
python -m scripts.experiments.quality ppl-dev
python -m scripts.experiments.quality lock
python -m scripts.experiments.quality test
python -m scripts.experiments.quality ppl-test
python -m scripts.experiments.quality report
```

The primary setting is T=0.5 and the secondary is greedy. Development sweeps both Zurich remasking policies over delta = 1, 2, 2.5, 3, 3.5, 4, 5, 6, the requested joint delta/lambda grid, native dgMARK base/3/5-beam, and unwatermarked/order-only controls. `plan` writes `refinements.json` with measured matching status and candidate interpolants. You can also run a specific refinement, for example `quality dev --temperature 0.5 --methods zurich:delta=2.75 joint:delta=1.75,order=1`, then score PPL and plan again.

The default low, middle and high costs are 0.05, 0.107 and 0.172 delta log PPL. The middle cost corresponds to the old greedy absolute log PPL 0.978 minus its null mean 0.871. The tolerance defaults to 0.025. Set `--costs` and `--tolerance` on `plan` and `lock` if developing alternative targets. Lock chooses the strongest tested Zurich within each target band and the strongest joint within the same band and tolerance of that Zurich point. It also identifies the strongest overlapping dgMARK development point, if one exists. Refine on development until each Zurich/joint target is matched, then lock. All measured dgMARK variants are carried to the held-out test to show their actual compute trade-offs. The held-out report uses the saved configuration lock and flags any quality mismatch.

The development `summary.csv` records every evaluated configuration. Each `quality/test/T*/` contains `summary.csv`, `paired.csv` (paired bootstrap 95% intervals), `tpr_vs_quality.png`, `tpr_vs_time.png`, and a blinded middle-point quality sheet. The summary includes synchronized inference time, actual model forward calls (including lookahead calls), and total forward calls divided by response tokens before the stop token. All clean-text generation detectors use the raw trimmed generated token IDs, as in the previous benchmark. Short outputs are included in primary detection and the >=100-token sensitivity analysis is also reported. The quality score is undefined for empty responses, so the table gives the number of valid paired PPL comparisons.

For blinded evaluation, give raters only `blind_quality.csv`. Ask them to prefer answer A, B, or tie based on factual correctness, relevance, completeness, and readability. Fill `preference_a_b_tie`, then import with `quality report --temperature 0.5 --ratings /path/to/filled.csv`. Keep `blind_quality_key.csv` away from raters.

### Experiment 3: scheduler isolation

```bash
python -m scripts.experiments.scheduler calibrate
python -m scripts.experiments.scheduler replay
python -m scripts.experiments.scheduler generate
python -m scripts.experiments.scheduler ppl
python -m scripts.experiments.scheduler report
```

The default is T=0.5. `replay` runs confidence trajectories at delta 0 and 2, then saves the identical mask states, proposals, confidence scores, gains, and expected edge energies in compressed JSONL. It evaluates lambda 1 and 2 and shuffled-score controls whose number of replaced commit slots is constrained to match the corresponding real scheduler exactly on each replayed state. `generate` completes the paired end-to-end arms, including native base dgMARK, and automatically fills missing reference replays. Replays are timed separately from normal generation. `replay_summary.csv` distinguishes whole-trajectory thirds and within-block thirds, with replacement percentages, log/probability cutoff gaps, confidence regret, and joint commit-set energy gains. `replay_per_prompt.csv` retains the paired replay statistics. `summary.csv` and `paired.csv` compare completed outputs.

### Experiments 4A and 4B: robustness

After the Experiment 2 test generation completes, both scripts use its locked middle point at T=0.5 by default. The five sources are unwatermarked, selected full Zurich, native base dgMARK, native 3-beam dgMARK, and selected joint. `--point low` or `--point high` selects the corresponding lock. Both scripts reuse the identical saved source responses.

```bash
python -m scripts.experiments.local_edits transform
python -m scripts.experiments.local_edits report
python -m scripts.experiments.paraphrasing transform
python -m scripts.experiments.paraphrasing report
```

4A independently edits original text at 0, 10, 20, 30, and 40 percent of whitespace-separated words. Random insertions/substitutions use a shared vocabulary from development null text. Context-aware substitutions use BERT-large with WordNet eligibility, preserving punctuation and reporting achieved edits when a valid replacement is unavailable. The exact Levenshtein edit distance divided by original word/token length is recorded alongside requested and achieved budgets. The matched-length panel compares edited and clean prefixes of `min(original_tokens, edited_tokens)` for each paired sample.

4B uses DIPPER-11B with lexical/order diversity settings 60/0 and 80/20 (three-sentence windows), a fixed Qwen2.5-7B-Instruct paraphrase prompt, and Helsinki-NLP English–Chinese–English back-translation. The dgMARK paper includes a 10% order-diversity condition. DIPPER's official controls support multiples of 20, so the second setting uses the nearest supported nonzero order diversity. See the [dgMARK paper](https://arxiv.org/abs/2601.22985) and [DIPPER model card](https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl). These are local models, with no external text-editing API required. `--attack` selects separate transforms for independent GPU jobs (`dipper_60_0`, `dipper_80_20`, `instruction`, `back_translation`, or local `deletion`, `insertion`, `substitution`, `context_substitution`).

All edited and clean robustness text is retokenized with the pinned LLaDA tokenizer. dgMARK uses its native sliding-window squared parity statistic (window 8), while Zurich/joint retain the green-list binomial detector. Both detectors receive thresholds from the same independently transformed calibration negatives at each attack, severity and observed-length condition. The reported held-out FPR reflects the separate transformed unwatermarked test outputs. TPR is conditional on reaching 50, 100, or 200 tokens, with coverage, missing-as-failure TPR, paired clean scores, realized edit fractions, and full-text results in the tables.

Outputs under `robustness/middle/T0.5/` include `local/summary.csv`, `local/local_edits.png`, `local/matched_length.png`, `paraphrase/summary.csv`, `paraphrase/paraphrase_length.png`, and appendix `roc_auc.csv`/`roc_auc.png`. For semantic fidelity, give reviewers only `paraphrase/blind_fidelity.csv`. Rate 5 for preserved meaning and details, 4 for minor losses, 3 for substantial omissions with the main meaning retained, 2 for major changes, and 1 for unrelated or contradictory text. Import the completed sheet with `paraphrasing report --ratings /path/to/filled.csv` to produce the per-method/per-attack fidelity summary.

### Slurm

The generic launcher uses the same Hopper/A100 environment as the existing joint comparison. Generation and transformation stages resume per shard and automatically use Slurm's array index/count. For example:

```bash
sbatch --array=0-7 scripts/bash/run_followup.sh temperature generate --temperature 0.5
sbatch --array=0-7 scripts/bash/run_followup.sh quality dev --temperature 0.5
sbatch --array=0-7 scripts/bash/run_followup.sh local_edits transform --attack context_substitution
sbatch scripts/bash/run_followup.sh quality ppl-dev --temperature 0.5
```

To extend the T=0.5 token-only JOLT sweep and regenerate Figure 2 plus the full-sweep figure, submit the four-GPU Rutgers pipeline from the login node:

```bash
bash scripts/bash/run_token_jolt_sweep.sh
```

It evaluates deltas 7, 8, 10, and 12 on four disjoint shards, then runs PPL scoring, refreshes the development summary, and regenerates both figures after the array succeeds. Set `PROJECT_DIR`, `VENV`, or the Slurm resource variables documented in the script when your Rutgers paths or GPU types differ.

Run each report, lock and PPL stage in a single process after the relevant generation/transform shards finish. Use separate output roots for different global settings. The scripts check prompt coverage before every report or configuration lock.
