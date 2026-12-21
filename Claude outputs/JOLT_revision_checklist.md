# JOLT — ICML revision checklist

Goal: strengthen the evidence for the order channel, validate the theory, and fill the eight-page main body without burying important findings in the appendix.

## 1. Before the theoretical experiment
- [ ] Save the current deterministic JOLT implementation and development results as a baseline.
- [ ] Reserve independent held-out prompts; do not use them for tuning or theory exploration.
- [ ] Specify the theory-faithful experiment: stochastic single-position scheduler, positive scheduler temperature τ, fixed beliefs and rewards, and λ = τδ.
- [ ] Distinguish token sampling temperature from scheduler temperature; verify confidence and reward definitions match Section 3.
- [ ] Choose development decoding states, small local KL budgets, metrics and seeds before inspecting results.
- [ ] Verify token and order reward variances and exact local KL calculations on small test cases.
- [ ] Move Appendix Table 5 into Section 4.3 and draft its discussion (can happen independently of the experiment).

## 2. Run the theory-faithful experiment
- [ ] Implement the stochastic version separately from existing deterministic JOLT.
- [ ] At fixed decoding states and proposals, calculate V_tok and V_ord under their respective base distributions.
- [ ] Compare token-only and joint exponential tilts at matched local KL budgets; solve for tilt strengths to match the actual KL rather than assuming equal δ gives equal cost.
- [ ] Compare measured local objective gains with the predictions sqrt(2ε V_tok) and sqrt(2ε(V_tok + V_ord)).
- [ ] Sweep small KL budgets and include larger budgets to characterize approximation error.
- [ ] Report predicted versus observed gain and joint versus token-only gain; include uncertainty across prompts/states.
- [ ] Optionally run full stochastic generations as a separate experiment; do not present full-generation detection or perplexity as direct verification of the local theorem.
- [ ] Save raw results, settings, scripts and plots.

## 3. After theory results: connect to practical JOLT
- [ ] Interpret whether the approximation works and where it breaks down.
- [ ] Use existing deterministic same-state replay to test whether order-reward variance predicts scheduling benefit (exploratory, not a theorem guarantee).
- [ ] Decide whether to retain current deterministic JOLT unchanged or develop a new variant. Treat the stochastic version as a validation experiment unless evidence warrants changing the main method.
- [ ] If the method changes, rerun affected development comparisons and select configurations using development data only.
- [ ] Finalize the theory-validation figure and draft the subsection, separating mathematical validation from evidence for practical decoding.

## 4. Development experiments and protocol freeze
- [ ] Run reduced-step experiments (e.g., 300, 150, 75 steps, subject to valid block scheduling); put full results in the appendix.
- [ ] Compare with token-only at comparable quality and recalibrate detectors for each decoding regime using separate calibration data.
- [ ] If resources allow, add robustness and task-level quality evaluations; keep extended results in the appendix.
- [ ] Select matched-quality JOLT and token-only operating points using development data; specify quality tolerance and primary comparison.
- [ ] Freeze methods, hyperparameters, seeds, prompt eligibility, calibration procedure, metrics and analysis plan before opening held-out results.

## 5. Independent held-out evaluation (confirmatory)
- [ ] Generate independent calibration outputs and freeze detector thresholds at the target FPR.
- [ ] Evaluate selected configurations on the reserved prompts (ideally 500–1,000 if feasible), with shared prompts across methods.
- [ ] Report TPR, observed FPR, Δlog PPL, sample counts and paired prompt-level bootstrap intervals for method differences.
- [ ] Include token-only as the primary comparison; include external baselines as resources permit.
- [ ] Report unfavorable or mixed results as well; do not retune on the held-out set.
- [ ] Add the held-out results table to Section 4.2.

## 6. Main-body writing (start independent edits early; finalize after results)
- [ ] Compress generic background in Section 2; retain DLM-KGW and dgMARK context.
- [ ] Section 4.1: explain development/calibration/test splits and distinguish nominal from observed FPR.
- [ ] Section 4.2: discuss the detection–quality frontier, held-out comparisons and observed-length results.
- [ ] Section 4.3: insert Table 5; discuss order-only signal, guided vs. shuffled scheduling, replacement-matched replay, temperature sensitivity and decoding-phase findings.
- [ ] Section 4.4: insert theory-validation figure and discuss assumptions, approximation accuracy and practical relevance.
- [ ] Section 4.5: retain inference timing and briefly discuss reduced-step experiments; refer readers to appendix.
- [ ] Give every substantive appendix experiment a main-body takeaway and reference; proofs need references, not repeated discussion.
- [ ] Add limitations: local vs. global objective, stochastic vs. deterministic scheduler, deduplication, calibration uncertainty, model coverage and robustness.
- [ ] Rewrite abstract, contributions and conclusion only after final results; avoid claims not supported by held-out evidence.
- [ ] Proofread notation, citations, captions and spelling; document reproducibility details.
- [ ] Recompile and verify the eight-page main-body limit.

## Extra-page budget (approximate)
| Addition | Pages |
|---|---:|
| Table 5 and mechanistic discussion | 0.35 |
| Theory validation | 0.25 |
| Held-out evaluation | 0.25 |
| Appendix takeaways | 0.10 |
| Calibration and limitations | 0.05 |
| Total | 1.00 |

Compress background for additional space if figures or tables require it.

**Critical dependency:** theory-faithful experiment → interpretation and practical-method decision → development experiments/configuration freeze → held-out test → final claims. Existing appendix discussion and editorial cleanup can proceed in parallel. Reduced-step experiments need not wait for held-out testing.
