# joint_cmp_T0.0_3313500 — preliminary summary (before PPL)

**Setup:** LLaDA-8B-Instruct, WaterBench (longform QA / finance QA / alpacafarm interleaved), 600 prompts × 14 methods = 8400 rows (all 8 shards complete).
gen_length=300, steps=300, block=25, **T=0.0 (argmax)**, remasking=low_confidence, **sched_tau=0.0**, gamma=0.25, belief_topk=50.
Detection stats use rows with n_tokens ≥ 100 (matching `summarize --min_tokens 100`); 560 null (`none`) samples.

## Detection (no PPL yet)

TPR@1%FPR is empirical: the threshold is the 1% quantile of the 560 null p-values (≈ the 6th-smallest p-value, so it's noisy).
`tokKL` = mean token-channel KL per committed token. `ord_chg` = fraction of commits whose position differs from the base top-k pick.

| method | n | TPR@1%FPR | TPR@5%FPR | p<1e-3 | green frac | tokKL/tok | ord_chg |
|---|---|---|---|---|---|---|---|
| none | 560 | (0.009) | (0.050) | 0.000 | 0.245 | 0 | 0 |
| dgmark | 522 | 0.751 | 0.902 | 0.592 | — (dg match 0.61) | 0 | 0.529 |
| zurich δ=1 | 551 | 0.163 | 0.396 | 0.018 | 0.287 | 0.0087 | 0 |
| zurich δ=2 | 548 | 0.582 | 0.808 | 0.215 | 0.329 | 0.0364 | 0 |
| zurich δ=4 | 554 | 0.975 | 0.995 | 0.904 | 0.426 | 0.1534 | 0 |
| zurich δ=6 | 559 | 0.996 | 1.000 | 0.975 | 0.531 | 0.3327 | 0 |
| order λ=0.5 | 558 | 0.039 | 0.156 | 0.002 | 0.265 | 0 | 0.095 |
| order λ=1 | 553 | 0.152 | 0.360 | 0.018 | 0.284 | 0 | 0.181 |
| order λ=2 | 547 | 0.324 | 0.572 | 0.064 | 0.303 | 0 | 0.318 |
| order λ=4 | 556 | 0.504 | 0.741 | 0.171 | 0.321 | 0 | 0.443 |
| joint δ=1,λ=1 | 555 | 0.569 | 0.791 | 0.202 | 0.327 | 0.0092 | 0.189 |
| joint δ=2,λ=1 | 557 | 0.896 | 0.957 | 0.625 | 0.371 | 0.0379 | 0.190 |
| joint δ=2,λ=2 | 549 | 0.958 | 0.982 | 0.816 | 0.399 | 0.0381 | 0.347 |
| joint δ=4,λ=1 | 551 | 0.989 | 0.995 | 0.967 | 0.471 | 0.1586 | 0.196 |

Null calibration: nominal p<0.01 fires on 0.5% of `none` for the green test and 1.1% for dgMARK, so both detectors are roughly calibrated.

### Takeaways
- Holding δ fixed, adding the order channel gives a large detection gain: δ=1 goes from 0.16 to 0.57 with λ=1, and δ=2 goes from 0.58 to 0.90 (λ=1) and 0.96 (λ=2). The two channels add up as expected.
- **These comparisons are not at matched cost.** The order channel's cost doesn't appear in any KL column (see below), so "joint δ=1,λ=1 ≈ zurich δ=2 at ¼ the KL" is **not** a valid claim yet. Only PPL can settle it.
- On its own, the order channel is weak per unit of reordering. λ=4 reorders 44% of commits and reaches TPR 0.50.
- dgMARK yields fewer ≥100-token samples (522 vs ~555) and shorter outputs (mean 243 vs ~255 tokens). This hints that the hard 1e4 ordering bonus has a quality cost.

## KL accounting issues (your suspicion is correct)

1. **`sel_kl_per_step` is 0 for every row.** `generate()` only accumulates it when `sched_tau > 0` (`watermarks/watermark.py:346`). This run used `sched_tau=0`, so the order channel's contribution is never logged. Joint rows show **only the token-channel KL**. That is why joint δ=2,λ=1 (0.0379) ≈ zurich δ=2 (0.0364), and why order-only rows show 0 KL despite reordering up to 44% of commits.
   - With a deterministic top-k scheduler there is no finite selection KL: the selection distributions are point masses on different sets. So this isn't a one-line fix. Options: (a) treat ΔlogPPL as the cost metric (what `summarize` plots); (b) rerun with `sched_tau>0` to get a real Plackett–Luce selection KL; (c) add a T=0 proxy diagnostic, e.g. the log-confidence regret per step, Σ base[top-k(base)] − Σ base[sel]. That needs a regen.
2. **The token KL at T=0 is a proxy.** Sampling is argmax, but the KL is computed between softmax(tilted) and softmax(base) at T=1. It's consistent across zurich and joint, but it isn't the actual output-distribution divergence.
3. **The token KL counts only the direct tilt.** It ignores downstream effects: different committed tokens change later logits. That's fine and standard, but it means summing token KL and selection KL wouldn't give a sequence-level KL either.
4. Cosmetic: **`z_green` is actually the green fraction**, not a z-score. Zurich's `detect` returns `scipy.binomtest(...).statistic`, which is the proportion (`alternative/zurich/.../diffusion_watermark.py:434`). `p_green` is correct, and `summarize` uses p-values, so results are unaffected.

## Next step
`scripts/bash/run_joint_compare_post.sh runs/joint_cmp_T0.0_3313500` → `ppl_Qwen_Qwen2.5-32B-Instruct.jsonl`, `summary.{csv,md}`, `tpr_vs_ppl.png`.
The `sel_kl/step` column in that summary will be all zeros. Ignore it for this run.
