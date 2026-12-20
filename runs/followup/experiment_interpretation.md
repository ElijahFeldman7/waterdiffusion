# Interpretation of the follow-up experiments

The completed development experiments support two especially strong findings.

1. **The scheduler identifies useful commit positions.** Its advantage over rate-matched shuffled scheduling is substantial, persists when output length is controlled, and is supported by identical-state replay.
2. **Joint is computationally efficient against dgMARK lookahead.** At T=0.5, joint and 5-beam dgMARK achieve identical detection at nearly identical PPL, with joint generating approximately three times faster.

The comparison against the strongest confidence-remasking token-only variant is more mixed. That distinction matters for how we frame the paper.

## Experimental status

| Experiment | Evaluation size | Status |
|---|---:|---|
| Temperature sweep | 80 prompts per temperature | Complete |
| Quality development sweep | 200 prompts per temperature | Complete |
| Scheduler isolation | 80 prompts, 160 replay trajectories | Complete |
| Quality-matched held-out evaluation | 600 prompts per temperature | Pending |
| Local edit robustness | 600 shared prompts | Pending |
| Paraphrasing robustness | 600 shared prompts | Pending |

All detection thresholds use 400 independent unwatermarked calibration prompts per temperature. Throughout this analysis, quality cost means the increase in log PPL relative to the unwatermarked generation at the same temperature. Lower cost is better. Confidence intervals use paired bootstrap resampling where differences are reported.

# Experiment 1 — Temperature sweep

## Does sampling unlock more potential from the scheduler?

### Detection performance

All methods use the same 80 evaluation prompts.

| Method | Greedy | T=0.3 | T=0.5 | T=0.7 |
|---|---:|---:|---:|---:|
| Full Zurich, random remasking | 46.3% | 7.5% | 7.5% | 28.8% |
| Token-only, confidence remasking | 61.3% | 11.3% | 15.0% | 22.5% |
| dgMARK | 63.8% | 91.3% | 81.3% | **97.5%** |
| dgMARK, native multinomial | — | 86.3% | 80.0% | **97.5%** |
| Order-only, λ=1 | 13.8% | 6.3% | 12.5% | 3.8% |
| **Joint, δ=2, λ=1** | **86.3%** | **33.8%** | **50.0%** | **63.8%** |

Joint outperforms the corresponding token-only configuration at every temperature. Within the sampled settings, increasing temperature from 0.3 to 0.7 increases joint detection by 30 percentage points. Token-only detection increases by approximately 11 percentage points over the same range. Greedy decoding remains our strongest absolute detection setting. Native dgMARK benefits enormously from sampling.

The effective token tilt is held constant across nonzero proposal temperatures. Greedy uses its discrete argmax convention. The empirical calibration FPR is 1% for each detector, and the observed pilot FPR ranges from 0% to 2.5% because the evaluation subset contains only 80 prompts.

### Quality costs

| Method | Greedy | T=0.3 | T=0.5 | T=0.7 |
|---|---:|---:|---:|---:|
| Full Zurich, random remasking | +0.476 | +0.409 | +0.568 | +0.806 |
| Token-only, confidence remasking | +0.058 | −0.011 | +0.025 | −0.032 |
| dgMARK | +0.162 | +0.160 | +0.239 | +0.269 |
| dgMARK, native multinomial | — | +0.180 | +0.252 | +0.289 |
| Order-only | +0.015 | +0.019 | +0.022 | −0.032 |
| **Joint** | **+0.103** | **+0.017** | **+0.067** | **+0.024** |

The T=0.7 joint result achieves 63.8% TPR with a relatively small estimated quality cost of 0.024, although uncertainty around that cost includes zero. dgMARK achieves much stronger detection at T=0.7 while incurring a substantially larger measured quality cost.

### Paired scheduler advantage

Comparing joint with token-only at the same δ=2:

| Temperature | TPR improvement | 95% paired CI | Detector-score improvement | Additional Δ log PPL |
|---|---:|---:|---:|---:|
| Greedy | +25.0 pp | [15.0, 36.2] | +1.595 | +0.045 |
| 0.3 | +22.5 pp | [11.3, 35.0] | +0.639 | +0.029 |
| 0.5 | +35.0 pp | [23.7, 46.3] | +1.069 | +0.042 |
| 0.7 | +41.3 pp | [28.7, 52.5] | +1.499 | +0.055 |

The detector score is −log₁₀ of the green-list detector's p-value. An improvement of 1.499 corresponds to approximately 32 times smaller geometric-mean p-values. Every paired detection improvement is positive across its entire confidence interval.

### Does sampling create more opportunities for scheduling?

| Temperature | Commit decisions changed by joint | TPR advantage over token-only |
|---|---:|---:|
| Greedy | 16.3% | +25.0 pp |
| 0.3 | 5.5% | +22.5 pp |
| 0.5 | 6.9% | +35.0 pp |
| 0.7 | 9.0% | +41.3 pp |

Restricting attention to the sampled temperatures, there is a clear relationship. From T=0.3 to T=0.7:

- Commit replacement increases by 3.59 percentage points, with a paired 95% CI of [2.82, 4.30].
- Joint's detection advantage increases by 18.75 percentage points, with a paired 95% CI of [2.5, 35.0].
- The paired detector-score advantage increases by 0.861.

This is evidence that higher proposal temperatures create additional opportunities for the scheduler within the sampled regime. The interpretation should account for the additional quality cost of scheduling. Experiment 2 examines whether increasing the token bias alone can achieve similar performance at that cost.

**Experiment 1 conclusion:** The scheduler's relative benefit survives sampling and grows across the sampled temperature grid. Greedy remains highly competitive.

[Temperature results](temperature/summary.csv) · [Paired comparisons](temperature/paired.csv)

# Experiment 2 — Quality-matched comparison

This experiment is critical for the main comparative claim. It reveals a substantially more nuanced picture than the fixed-strength temperature sweep.

## 2.1 Full Zurich sweep

Each cell contains **TPR / Δ log PPL**.

| δ | Greedy, confidence | Greedy, random | T=0.5, confidence | T=0.5, random |
|---:|---:|---:|---:|---:|
| 1 | 17.0% / 0.020 | 16.5% / 0.369 | 3.0% / 0.012 | 2.5% / 0.519 |
| 2 | 55.0% / 0.041 | 47.0% / 0.430 | 16.5% / 0.023 | 11.5% / 0.542 |
| 2.5 | 76.0% / 0.057 | 66.0% / 0.476 | 24.0% / 0.019 | 22.5% / 0.557 |
| 3 | 85.0% / 0.087 | 74.0% / 0.476 | 37.0% / 0.028 | 31.5% / 0.558 |
| 3.5 | 92.5% / 0.117 | 86.5% / 0.521 | 51.0% / 0.037 | 44.5% / 0.581 |
| 4 | 96.5% / 0.180 | 91.0% / 0.573 | 65.5% / 0.038 | 53.5% / 0.591 |
| 5 | 98.5% / 0.246 | 94.0% / 0.701 | 79.5% / 0.072 | 74.5% / 0.678 |
| 6 | 99.0% / 0.308 | 97.0% / 0.880 | 89.0% / 0.103 | 85.5% / 0.695 |

### The remasking distinction matters enormously

The confidence-remasking Zurich control is much stronger in terms of quality-adjusted detection than the published random-remasking configuration. Both use Zurich's full token tilt. The confidence-remasking control has λ=0.

In our experimental setup, random remasking introduces a substantial overall quality penalty. An unwatermarked random-remasking control would be needed to quantify how much of that penalty comes from the remasking policy itself. From a research perspective, including confidence remasking makes this a much harder and more informative comparison.

## 2.2 Joint sweep

Each cell contains **TPR / Δ log PPL**.

| δ | λ | Greedy | T=0.5 |
|---:|---:|---:|---:|
| 1 | 0.5 | 30.5% / 0.053 | 11.0% / 0.002 |
| 1 | 1 | 59.0% / 0.036 | 31.0% / 0.033 |
| 1 | 2 | 76.5% / 0.098 | 72.5% / 0.149 |
| 2 | 0.5 | 72.5% / 0.065 | 30.5% / 0.023 |
| 2 | 1 | 88.0% / 0.103 | 51.0% / 0.073 |
| 2 | 2 | 92.0% / 0.150 | 89.5% / 0.198 |
| 3 | 0.5 | 94.0% / 0.117 | 56.5% / 0.049 |
| 3 | 1 | 95.0% / 0.142 | 75.0% / 0.081 |
| 3 | 2 | 98.0% / 0.236 | 94.0% / 0.239 |
| 4 | 0.5 | 97.0% / 0.197 | 76.5% / 0.069 |
| 4 | 1 | 98.0% / 0.257 | 89.5% / 0.125 |
| 4 | 2 | 99.0% / 0.382 | 97.5% / 0.296 |

At every δ, increasing λ generally improves detection substantially. However, λ also carries a quality cost. At T=0.5 and δ=2, increasing λ from 0.5 to 2 raises TPR from 30.5% to 89.5%, while quality cost increases from 0.023 to 0.198.

The scheduler is a powerful additional control channel, and the optimal allocation of watermark strength between δ and λ remains an empirical question.

## 2.3 Which method is best under a quality budget?

The following table shows the highest measured TPR for any configuration at or below the specified quality budget.

| Temperature | Δ log PPL budget | Best token-only | Best joint | Best dgMARK |
|---|---:|---:|---:|---:|
| Greedy | 0.050 | 55.0% | **59.0%** | — |
| Greedy | 0.107 | 85.0% | **88.0%** | — |
| Greedy | 0.172 | 92.5% | 95.0% | **96.0%** |
| T=0.5 | 0.050 | **65.5%** | 56.5% | — |
| T=0.5 | 0.107 | **89.0%** | 76.5% | — |
| T=0.5 | 0.172 | 89.0% | **89.5%** | — |
| T=0.5 | 0.250 | 89.0% | **94.0%** | 83.5% |
| T=0.5 | 0.300 | 89.0% | **97.5%** | **97.5%** |

**Greedy:** Joint provides modest improvements at the lower and middle quality budgets.

**Sampled T=0.5:** Token-only performs better at low and moderate quality costs. Joint becomes competitive at higher costs.

The sampled confidence-remasking Zurich sweep currently ends at a quality cost of 0.103. Its higher-cost frontier remains unmeasured. Consequently, the apparent joint advantage at costs of 0.25–0.30 still needs a stronger Zurich sweep.

[Sampled quality frontier](../../scripts/graphs/outputs/joint_comparison.pdf) · [Greedy quality frontier](../../scripts/graphs/outputs/joint_comparison_greedy.pdf)

## 2.4 Closely matched quality comparisons

These are the measured development pairs selected near the intended low and middle targets.

| Setting | Joint cost | Token-only cost | Joint TPR | Token-only TPR | Paired TPR difference (95% CI) |
|---|---:|---:|---:|---:|---:|
| Greedy, low | 0.065 | 0.057 | 72.5% | 76.0% | −3.5 pp [−10.0, +3.5] |
| Greedy, middle | 0.1171 | 0.1174 | 94.0% | 92.5% | +1.5 pp [−2.5, +5.5] |
| T=0.5, low | 0.069 | 0.072 | 76.5% | 79.5% | −3.0 pp [−9.0, +3.5] |
| T=0.5, middle | 0.125 | 0.103 | 89.5% | 89.0% | +0.5 pp [−5.0, +6.0] |

**This is the biggest unresolved issue for claiming superiority over Zurich.**

All four paired confidence intervals include zero. In the nearly exact greedy middle-quality match, joint achieves 94.0% against 92.5%, a promising but statistically inconclusive improvement. The denser Zurich sweep successfully fills the gap in the original comparison. The high quality targets require further refinement before the configurations are locked.

### Connection to the original 89.6% result

| Measurement | Previous greedy run | New greedy development run |
|---|---:|---:|
| Unwatermarked log PPL | 0.871 | 0.930 |
| Joint δ=2, λ=1 log PPL | 0.978 | 1.033 |
| Δ log PPL | 0.107 | 0.103 |
| Joint TPR | 89.6% | 88.0% |

The original result replicates quite closely when expressed as relative quality cost. The unwatermarked PPL differs across prompt sets, so absolute log PPL is less useful for comparing the two studies.

# Experiment 2 — Comparison against dgMARK

## 2.5 Native lookahead results

| Temperature | dgMARK configuration | TPR | Δ log PPL | Time | Forward passes per response |
|---|---|---:|---:|---:|---:|
| Greedy | Base | 57.5% | 0.154 | 16.1s | 300 |
| Greedy | 3-beam | 96.0% | 0.166 | 44.5s | 855 |
| Greedy | 5-beam | 97.5% | 0.188 | 61.8s | 1,196 |
| T=0.5 | Base | 83.5% | 0.230 | 18.8s | 300 |
| T=0.5 | 3-beam | 93.5% | 0.265 | 51.1s | 849 |
| T=0.5 | 5-beam | 97.5% | 0.293 | 70.8s | 1,189 |

Lookahead is extremely effective. Particularly under greedy decoding, 3-beam lookahead raises detection by 38.5 percentage points with a relatively small incremental PPL cost. Its cost is primarily computational.

## 2.6 Direct comparisons around matched quality

| Setting | Joint configuration | dgMARK | Costs, joint / dgMARK | TPR, joint / dgMARK | Paired TPR difference (95% CI) |
|---|---|---|---:|---:|---:|
| Greedy | δ=3, λ=1 | Base | 0.142 / 0.154 | 95.0% / 57.5% | **+37.5 pp [30.5, 45.0]** |
| Greedy | δ=3, λ=1 | 3-beam | 0.142 / 0.166 | 95.0% / 96.0% | −1.0 pp [−4.5, 2.5] |
| Greedy | δ=4, λ=0.5 | 5-beam | 0.197 / 0.188 | 97.0% / 97.5% | −0.5 pp [−3.0, 1.5] |
| T=0.5 | δ=3, λ=2 | Base | 0.239 / 0.230 | 94.0% / 83.5% | **+10.5 pp [5.5, 16.0]** |
| T=0.5 | δ=3, λ=2 | 3-beam | 0.239 / 0.265 | 94.0% / 93.5% | +0.5 pp [−3.0, 4.5] |
| T=0.5 | δ=4, λ=2 | 5-beam | 0.296 / 0.293 | 97.5% / 97.5% | 0.0 pp [−2.5, 3.0] |

Joint achieves significantly stronger detection than base dgMARK around comparable quality costs. Against the lookahead variants, joint achieves similar detection with fewer model evaluations. The sampled 3-beam comparison is slightly outside the specified 0.025 quality tolerance, so it remains an approximate comparison.

## 2.7 The strongest efficiency result

At T=0.5:

| Metric | Joint δ=4, λ=2 | dgMARK 5-beam |
|---|---:|---:|
| TPR | **97.5%** | **97.5%** |
| Log PPL | 1.277 | 1.275 |
| Δ log PPL | 0.296 | 0.293 |
| Mean inference time | **23.51s** | 70.78s |
| Forward passes | **300** | 1,188.85 |
| Forward passes per generated token | **1.15** | 4.77 |
| Mean generated tokens | 260.7 | 249.4 |

The paired quality difference is just **0.0025 log PPL**, with a 95% CI of approximately [−0.038, +0.044].

Joint achieves:

- **3.01× faster inference.**
- **3.96× fewer model forward passes.**
- **4.14× fewer forward passes per generated token.**

All 200 prompt pairs were evaluated on the same GPU model within each pair.

| GPU | Joint | dgMARK 5-beam | Speedup |
|---|---:|---:|---:|
| A100 40GB | 19.93s | 60.99s | 3.06× |
| L40S | 28.35s | 84.02s | 2.96× |

The speed advantage is consistent across both GPU architectures. This supports a clear paper claim about optimizing the commit decision using the existing model predictions, while achieving detection comparable to a computationally expensive lookahead procedure.

[Sampled efficiency figure](../../scripts/graphs/outputs/joint_comparison_time.pdf)

# Experiment 3 — Scheduler isolation

**This is the strongest scientific evidence for the proposed method.** The purpose of the experiment is to determine whether the score identifies genuinely valuable commit positions.

## 3.1 End-to-end results

All conditions use T=0.5 and the same 80 prompts.

### Order-only block, δ=0

| Scheduler | TPR | Green fraction | Commit slots replaced | Δ log PPL |
|---|---:|---:|---:|---:|
| Confidence | 2.5% | 24.6% | 0% | 0.000 |
| Shuffled, λ=1 | 6.3% | 25.7% | 7.1% | −0.006 |
| **Ours, λ=1** | **12.5%** | **28.0%** | 7.2% | −0.003 |
| Shuffled, λ=2 | 12.5% | 27.8% | 18.3% | 0.061 |
| **Ours, λ=2** | **33.8%** | **31.3%** | 15.9% | 0.093 |

With zero token tilt, our scheduler can increase the final green fraction from 24.6% to 31.3%. The λ=2 shuffled scheduler changes more positions and achieves substantially weaker detection.

### Joint block, δ=2

| Scheduler | TPR | Green fraction | Commit slots replaced | Δ log PPL |
|---|---:|---:|---:|---:|
| Confidence | 17.5% | 28.8% | 0% | 0.011 |
| Shuffled, λ=1 | 28.8% | 30.4% | 7.7% | 0.032 |
| **Ours, λ=1** | **46.3%** | **33.1%** | 7.0% | 0.075 |
| Shuffled, λ=2 | 41.3% | 31.3% | 18.6% | 0.142 |
| **Ours, λ=2** | **90.0%** | **37.4%** | 17.0% | 0.154 |

The most important comparison is the bottom two rows. The actual scheduler achieves **90% TPR versus 41.3% for shuffled scheduling**, despite replacing fewer commit slots during completed generation. Their measured quality costs are close.

## 3.2 Paired effects of using the actual scheduling score

| Token tilt | λ | TPR improvement over shuffle | 95% paired CI | Quality difference |
|---|---:|---:|---:|---:|
| δ=0 | 1 | +6.3 pp | [−2.5, +15.0] | +0.003 |
| δ=0 | 2 | +21.3 pp | [+8.7, +33.8] | +0.032 |
| δ=2 | 1 | +17.5 pp | [+6.2, +28.7] | +0.043 |
| δ=2 | 2 | **+48.8 pp** | **[+38.7, +60.0]** | **+0.011** |

For δ=2 and λ=2, the paired quality difference has a 95% CI of [−0.039, +0.065]. The measured detection advantage is large, while the measured quality difference is small and uncertain. This is excellent evidence that the information contained in the order score contributes to successful watermarking.

## 3.3 Identical-state replay

This part evaluates all schedulers on exactly the same masked states and token proposals. There are 160 reference trajectories, covering approximately 48,000 decoding steps. The shuffled control is constrained to the same replacement count as the actual scheduler on each replayed state.

| δ | λ | Replacement rate, both arms | Real energy gain | Shuffled energy gain | Improvement |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 7.94% | 0.0395 | 0.0180 | 2.20× |
| 0 | 2 | 19.76% | 0.1120 | 0.0263 | 4.26× |
| 2 | 1 | 7.59% | 0.0380 | 0.0163 | 2.33× |
| 2 | 2 | 20.20% | 0.1136 | 0.0251 | **4.53×** |

Energy gain is the estimated improvement in green energy per commit relative to confidence scheduling.

At δ=2, λ=2, the paired estimated energy advantage over shuffle is **0.0885 [95% CI: 0.0799, 0.0972]**. The improvement is consistent across prompts.

### Is the scheduler simply sacrificing more confidence?

| Configuration | Real confidence regret | Shuffled confidence regret |
|---|---:|---:|
| δ=2, λ=1 | 0.0223 | 0.0203 |
| δ=2, λ=2 | 0.1376 | 0.1120 |

At λ=2, the actual scheduler accepts somewhat greater confidence regret. The replacement-rate control therefore matches the frequency of changed decisions exactly, while confidence cost differs. Nevertheless, the estimated green-energy improvement per unit of confidence regret is approximately 3.7× higher for the actual scheduler. The end-to-end PPL comparison provides additional evidence that this advantage translates into completed text at similar measured quality.

## 3.4 When does scheduling matter most?

For δ=2 and λ=2:

| Phase | Confidence gap at cutoff | Replacement rate | Real energy gain | Shuffled energy gain |
|---|---:|---:|---:|---:|
| Whole generation — early | 0.175 | 25.0% | 0.142 | 0.036 |
| Whole generation — middle | 0.135 | 20.3% | 0.111 | 0.025 |
| Whole generation — late | 0.086 | 15.3% | 0.088 | 0.014 |
| Within block — early | 0.129 | 20.6% | 0.117 | 0.019 |
| Within block — middle | 0.123 | 22.3% | 0.127 | 0.024 |
| Within block — late | 0.146 | 17.7% | 0.097 | 0.033 |

The whole-generation analysis shows that the scheduler makes more changes and obtains greater estimated gains earlier in generation. Within each block, the middle steps provide the greatest opportunity. This is consistent with the availability of useful alternative masked positions during the block. Both patterns support reporting the stepwise analysis in the paper.

## 3.5 Controlling for output length

One potential explanation for the end-to-end detection improvement is that the real scheduler produces longer responses. The saved clean outputs were rescored at identical prefix lengths using the reconstructed original detector. Full-response rescoring was verified against all 880 saved scheduler scores to within floating-point precision.

For δ=2 and λ=2:

| Observed tokens | Shared eligible prompts | Confidence | Shuffled | Our scheduler |
|---|---:|---:|---:|---:|
| 50 | 77 | 7.8% | 11.7% | **33.8%** |
| 100 | 64 | 9.4% | 21.9% | **60.9%** |
| 200 | 43 | 14.0% | 34.9% | **81.4%** |
| Full | 80 | 17.5% | 41.3% | **90.0%** |

At 200 identical observed tokens, the scheduler still improves over shuffle by **46.5 percentage points**, with a 95% CI of [30.2, 62.8]. The increased final green fraction and fixed-length detection results reinforce the mechanistic interpretation.

## 3.6 Comparison with native order-only dgMARK

| Method | TPR | Δ log PPL | Inference time |
|---|---:|---:|---:|
| Our order-only, λ=1 | 12.5% | −0.003 | 14.8s |
| Our order-only, λ=2 | 33.8% | 0.093 | 14.8s |
| Native base dgMARK | 82.5% | 0.214 | 16.4s |

dgMARK is considerably stronger as a standalone order-only watermark, with a higher measured quality cost. The most compelling application of our scheduler is its combination with token bias.

[Scheduler summary](scheduler/pilot/T0.5/summary.csv) · [Paired effects](scheduler/pilot/T0.5/paired.csv) · [Replay results](scheduler/pilot/T0.5/replay_summary.csv)

# Experiments 4A and 4B — Robustness

These experiments await the locked held-out source generations. However, the clean-text prefix analysis already reveals an important distinction between joint and dgMARK.

## Detection at controlled clean-text lengths

Using the configurations that achieved 97.5% full-text TPR at closely matched quality in the sampled development experiment:

| Observed length | Shared eligible prompts | Joint | dgMARK 5-beam |
|---|---:|---:|---:|
| 50 tokens | 197 | 59.4% | **83.2%** |
| 100 tokens | 172 | 87.8% | **98.3%** |
| 200 tokens | 140 | 96.4% | **99.3%** |
| Full text | 200 | **97.5%** | **97.5%** |

Although full-length detection is identical, dgMARK reaches strong detectability much earlier. This matters when interpreting subsequent robustness attacks because deletions and paraphrases may shorten outputs substantially. These clean-prefix measurements use the generation detectors and independently calibrated length-specific thresholds.

## What the robustness study needs to establish

| Experiment | Scientific question |
|---|---|
| Random deletion | How quickly does detection degrade as original token contexts are removed? |
| Random insertion | How well does the detector tolerate disruptions to position and context? |
| Random substitution | How sensitive is detection to local token replacement at approximately constant length? |
| Context-aware substitution | Does robustness persist under plausible lexical edits? |
| DIPPER | How much detection survives lexical and sentence-order changes? |
| Back-translation | How much watermark signal survives substantial re-expression? |

The planned dgMARK sliding-window detector and our context-hashed detector have different structural properties. The transformed-text experiments will establish their relative robustness under these conditions.

# Overall assessment

| Proposed scientific claim | Current evidence |
|---|---|
| The scheduling score identifies valuable commit positions | **Strong** |
| Scheduler gains exceed gains from changing order arbitrarily | **Strong** |
| Joint improves detection over token-only at fixed δ | **Strong** |
| Joint universally improves upon the best quality-matched token-only configuration | Inconclusive |
| Joint competes with dgMARK lookahead at lower inference cost | **Strong development evidence** |
| Joint has superior short-text detection | Current evidence favors dgMARK |
| The results generalize to held-out prompts | Pending |
| Joint is robust under editing and paraphrasing | Pending |

**The mechanistic result is the centerpiece of the paper.** It provides a controlled explanation of why the proposed order score works. The quality-matched computational advantage against dgMARK provides its practical motivation.

The strongest remaining challenge is the confidence-remasking token-only baseline, particularly under sampled decoding. The development results show that increasing δ alone can be highly competitive at low and medium quality costs. The high-cost Zurich sweep and locked held-out evaluation will determine how broadly we can claim a superior quality–detection frontier.
