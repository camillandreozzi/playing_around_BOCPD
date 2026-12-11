# Decision rules for Bayesian watermark localisation

11 December 2026

## Executive summary

A Bayesian change-point model gives every token a posterior probability of being watermarked. A decision rule turns those probabilities into a predicted region. This study holds the posterior fixed and compares six rules, A to F, on 4,800 simulated documents from a controlled synthetic experiment and the repository's red–green (RG) benchmark.

**Recommended rule.** Test the document with the Bayes-factor gate at α = 0.05. If it passes, select every token whose posterior watermark probability exceeds 0.8 (rule C, cost ratio 4). Compared with the existing detector (rule E at q = 0.05):

| | Synthetic: existing | Synthetic: recommended | Benchmark: existing | Benchmark: recommended |
|---|---:|---:|---:|---:|
| Mean IoU | 0.449 | **0.495** | 0.337 | **0.399** |
| Empirical FDR | 0.055 | 0.074 | 0.035 | 0.056 |
| False positives on unwatermarked documents | 0.2% | 1.3% | 0.0% | 3.5% |

The IoU gains are +0.046 [0.037, 0.055] and +0.063 [0.056, 0.069]. The 0.8 cut-off was one of four fixed in advance, but it was picked after seeing these results, so it should be confirmed on new documents.

**Answers to the research questions**

1. **Best objective.** No rule wins on every metric. At an equal empirical FDR of 0.10, thresholding the posterior (B, C) gives the highest IoU, then F, then E. At FDR 0.025 and below, E and F are as good or better.
2. **F against E.** F is better, but the gain depends on q: +0.001 to +0.002 IoU at q = 0.05, +0.007 to +0.012 at q = 0.10, and +0.029 to +0.051 at q = 0.20, always with lower FDR. At an equal FDR of 0.10 it is +0.023 to +0.042.
3. **Where rules differ.** F and E separate on strong, long, contiguous watermarks. Strict and permissive rules separate on watermarks of intermediate strength. Splitting the watermark into short segments hurts every rule. Text entropy was not simulated, so nothing can be said about it.
4. **Bayesian FDR.** It does not guarantee empirical FDR. Among documents where E (q = 0.05) selects something, the realised false-discovery proportion is 0.07 to 0.09. The excess is largest when a document has several watermarked segments, which the model tends to merge.
5. **Global gate.** At α = 0.05 it costs E and F nothing up to q = 0.20. It costs B 0.006 to 0.020 IoU and D 0.005 to 0.041. B and D need it: without it, D flags 51% of unwatermarked 1,024-token documents.
6. **Inference against decision-making.** At FDR near 0.05, replacing WISER with the Bayesian posterior gains 0.045 to 0.072 IoU. Replacing rule E with F gains 0.004 to 0.013, and with a threshold 0.016 to 0.028. At larger FDR budgets the decision rule matters more.
7. **Ranked approximation.** It is accurate. It found the global optimum in 12,572 of 12,600 exhaustive checks and never lost more than 0.006 expected IoU. These checks cover documents of at most 12 tokens.
8. **Practical meaning.** Thresholding instead of E, and F instead of E at q = 0.20, are worthwhile. F instead of E at q ≤ 0.05 is statistically significant and negligible.

## 1. Mathematical formulation

### Model

Let $G_t\in\{0,1\}$ indicate a green token, with green probability $\gamma$ in unwatermarked text. The document is split into segments, and a new one starts at each token with probability $h=0.01$. Each segment has its own effective watermark strength $\varphi$:

$$
G_t\mid\varphi\sim\mathrm{Bernoulli}\big(\gamma+(1-\gamma)\varphi\big),\qquad
\varphi\sim\tfrac12\,\delta_0+\tfrac12\,\mathrm{Beta}(1,1).
$$

A token counts as watermarked, $Z_t=1$, when its segment has $\varphi>0.05$. Inference is exact. It yields the marginals $\pi_t=P(Z_t=1\mid G)$ and joint draws of the whole mask $Z$.

### Decision rules

For a predicted mask $d$, let $T=\sum d_tZ_t$ be the true discoveries, $V=\sum d_t(1-Z_t)$ the false discoveries, $U=\sum(1-d_t)Z_t$ the misses and $R=\sum d_t$ the number selected. The posterior (Bayesian) FDR of a mask is

$$
\mathrm{BFDR}(d)=\frac{\sum_t d_t(1-\pi_t)}{\max(R,1)} .
$$

| Rule | Objective | Decision |
|---|---|---|
| A | max $E[T]$ | Select every token |
| B | min $E[V+U]$ | $\pi_t>\tfrac12$ |
| C | min $E[c_{FP}V+c_{FN}U]$ | $\pi_t>r/(1+r)$ with $r=c_{FP}/c_{FN}$; $r=2,4,9,19$ gives 0.67, 0.80, 0.90, 0.95 |
| D | max $E[\mathrm{IoU}]$ | Best top-$k$ set |
| E | max $E[T]$ subject to BFDR ≤ q | Largest top-$k$ set with BFDR ≤ q |
| F | max $E[\mathrm{IoU}]$ subject to BFDR ≤ q | Best top-$k$ set with BFDR ≤ q |

E at q = 0.05 is the existing detector; the two gave the same mask on all 4,800 documents.

**All six rules select the top $k$ tokens of one ranking by $\pi_t$.** They differ only in $k$. B and C cut every document at the same probability. D, E and F choose a separate cut for each document. For D and F, searching only top-$k$ sets is an approximation (Section 6). Expected IoU is averaged over 256 joint draws, with IoU(∅, ∅) = 1.

### Document gate

The gate keeps a mask only if the document's log Bayes factor against "no watermark anywhere" exceeds a threshold $c_{n,\alpha}$. The threshold is set on 4,000 separate simulated null documents of the same length.

## 2. Experimental design

| | Synthetic | RG benchmark |
|---|---|---|
| Documents | 800 watermarked, 1,000 null | 2,600 watermarked, 400 null |
| Length; γ | 400; 0.25 | 256 or 1,024; 0.5 |
| Watermarked share (magnitude) | 10%, 40% | 50%, or 100% in one case |
| Segments (dispersion) | 1 or 3, random positions | 1, 2 or 8, fixed positions |
| Strength | Green probability $p_1$ = 0.45, 0.65 | Boost δ = 0.5, 1, 2 × prevalence 0.25, 0.5, 1 |
| Replicates per case | 100 | 200 |

The RG benchmark is the more realistic of the two: only some tokens inside a region carry the watermark. It is still a simulation and contains no language-model text.

- **Metrics.** IoU, recall and the false-discovery proportion (FDP) are averaged over watermarked documents. An empty mask has FDP 0. *Empirical FDR* is the mean FDP. *TPR* and *document FPR* are the shares of watermarked and null documents with any token selected.
- **Uncertainty.** Brackets are 95% paired bootstrap intervals over documents. "Significant" means the interval excludes zero, without correction for multiple comparisons.
- **Equal-FDR comparisons.** Each family's IoU is interpolated at the stated empirical FDR, and recomputed in every bootstrap resample.
- **Practical significance.** I treat 0.02 IoU as the smallest worthwhile difference. For a 160-token region, that is a boundary error of about 3 tokens. The value was chosen while writing this report.

## 3. Synthetic results

**Table 1. Synthetic experiment, no gate.** Precision covers documents with a selection.

| Rule | IoU | Recall | Precision | Empirical FDR | TPR | Document FPR |
|---|---:|---:|---:|---:|---:|---:|
| A: every token | 0.250 [0.240, 0.261] | 1.000 | 0.250 | 0.750 | 1.000 | 1.000 |
| **B: π > 0.5** | **0.553 [0.528, 0.578]** | 0.676 | 0.780 | 0.181 | 0.823 | 0.089 |
| C: π > 0.67 | 0.534 [0.508, 0.560] | 0.605 | 0.848 | 0.119 | 0.780 | 0.037 |
| C: π > 0.8 | 0.495 [0.469, 0.522] | 0.533 | 0.899 | 0.074 | 0.733 | 0.013 |
| C: π > 0.9 | 0.434 [0.409, 0.460] | 0.451 | 0.942 | 0.039 | 0.679 | 0.004 |
| D: max E[IoU] | 0.548 [0.522, 0.573] | 0.709 | 0.744 | 0.209 | 0.816 | 0.075 |
| E: q = 0.05 (existing) | 0.449 [0.422, 0.477] | 0.486 | 0.913 | 0.055 | 0.632 | 0.002 |
| E: q = 0.10 | 0.475 [0.449, 0.502] | 0.554 | 0.845 | 0.105 | 0.679 | 0.004 |
| E: q = 0.20 | 0.467 [0.444, 0.491] | 0.633 | 0.726 | 0.200 | 0.733 | 0.013 |
| F: q = 0.05 | 0.451 [0.423, 0.479] | 0.484 | 0.918 | 0.052 | 0.631 | 0.002 |
| F: q = 0.10 | 0.487 [0.460, 0.515] | 0.548 | 0.870 | 0.088 | 0.676 | 0.004 |
| F: q = 0.20 | 0.518 [0.492, 0.544] | 0.615 | 0.818 | 0.133 | 0.731 | 0.013 |
| WISER, defaults | 0.374 [0.349, 0.400] | 0.393 | 0.917 | 0.052 | 0.631 | 0.014 |

B has the highest IoU. D is slightly lower (−0.005 [−0.010, −0.000]) and has more false discoveries, so maximising expected IoU directly does not pay here. E's IoU peaks near q = 0.15 and then falls.

![IoU against empirical FDR, synthetic](synthetic/figures/pareto_iou_fdr.png)

*Figure 1. Mean IoU against empirical FDR, synthetic. Threshold rules (green) lie on or above F (orange), and F on or above E (blue), once FDR passes about 0.04.*

### F against E

**Table 2. F minus E at the same nominal q.** "Masks differ" is the share of watermarked documents where the two rules disagree.

| q | Synthetic: IoU | Synthetic: FDR | Masks differ | Benchmark: IoU | Benchmark: FDR | Masks differ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.000 | 0.000 | 0.1% | 0.000 | 0.000 | 0% |
| 0.05 | +0.002 [0.001, 0.003] | −0.003 | 14% | +0.001 [0.001, 0.001] | −0.002 | 9% |
| 0.10 | +0.012 [0.009, 0.014] | −0.018 | 34% | +0.007 [0.006, 0.008] | −0.010 | 19% |
| 0.15 | +0.029 [0.025, 0.033] | −0.040 | 46% | +0.017 [0.015, 0.018] | −0.023 | 27% |
| 0.20 | +0.051 [0.045, 0.057] | −0.067 | 55% | +0.029 [0.026, 0.032] | −0.039 | 34% |

The cost is recall: −0.017 and −0.011 at q = 0.20.

**Table 3. IoU differences at the same empirical FDR.** "Threshold" is the B/C family with a continuous cut-off.

| FDR | Synthetic: F − E | Synthetic: threshold − F | Benchmark: F − E | Benchmark: threshold − F |
|---:|---:|---:|---:|---:|
| 0.01 | 0.000 [0.000, 0.000] | −0.009 [−0.039, 0.002] | 0.000 [0.000, 0.000] | −0.036 [−0.047, −0.021] |
| 0.025 | +0.001 [0.000, 0.002] | +0.001 [−0.028, 0.018] | +0.002 [0.001, 0.004] | −0.010 [−0.022, 0.003] |
| 0.05 | +0.004 [0.003, 0.008] | +0.011 [−0.002, 0.025] | +0.013 [0.009, 0.016] | +0.016 [0.006, 0.024] |
| 0.10 | +0.023 [0.015, 0.033] | +0.026 [0.017, 0.036] | +0.042 [0.036, 0.049] | +0.021 [0.014, 0.028] |
| 0.15 | +0.047 [0.037, 0.060] | +0.021 [0.013, 0.030] | +0.090 [0.078, 0.102] | +0.015 [0.007, 0.021] |

**F improves on E, and simple thresholding improves on F.** When the cut-off was chosen on a random half of the documents to reach FDR 0.10 and scored on the other half, the threshold beat F in all 200 splits of both experiments.

The reason is how each rule spends its error budget. E must add tokens until a document's average posterior null probability reaches q. In a clear document, where the region itself uses almost none of that budget, E spends the rest on doubtful tokens around the edges. F is free to stop. A common threshold goes further and lets the budget differ between documents, so clear documents stay clean and uncertain ones may take more risk.

### By magnitude, dispersion and strength

**Table 4. Synthetic IoU by configuration.**

| Watermarked share | Segments × length | $p_1$ | E, q = 0.05 | B | B − E | F − E at q = 0.10 | F − E at q = 0.20 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10% | 1 × 40 | 0.45 | 0.088 | 0.269 | +0.181 | +0.001 | +0.003 |
| 10% | 1 × 40 | 0.65 | 0.655 | 0.746 | +0.091 | +0.004 | +0.053 |
| 10% | 3 × 13 | 0.45 | 0.007 | 0.053 | +0.046 | 0.000 | 0.000 |
| 10% | 3 × 13 | 0.65 | 0.102 | 0.242 | +0.141 | 0.000 | −0.001 |
| 40% | 1 × 160 | 0.45 | 0.708 | 0.838 | +0.130 | +0.010 | +0.073 |
| 40% | 1 × 160 | 0.65 | 0.932 | 0.931 | 0.000 | +0.061 | +0.173 |
| 40% | 3 × 53 | 0.45 | 0.268 | 0.537 | +0.269 | 0.000 | +0.003 |
| 40% | 3 × 53 | 0.65 | 0.834 | 0.809 | −0.025 | +0.016 | +0.102 |

**Averages over the other two factors**

| Factor | Level | E, q = 0.05 | B | B − E | F − E at q = 0.20 |
|---|---|---:|---:|---:|---:|
| Magnitude (watermarked share) | 10% | 0.213 | 0.328 | +0.115 | +0.014 |
| | 40% | 0.685 | 0.779 | +0.093 | +0.088 |
| Dispersion (segments) | 1 | 0.596 | 0.696 | +0.100 | +0.076 |
| | 3 | 0.303 | 0.410 | +0.108 | +0.026 |
| Strength ($p_1$) | 0.45 | 0.268 | 0.424 | +0.156 | +0.020 |
| | 0.65 | 0.631 | 0.682 | +0.052 | +0.082 |

The two comparisons matter in opposite regimes. F gains on E when the watermark is large, contiguous and strong. B gains on E mainly when it is weak, because E then often selects nothing. Magnitude and dispersion change every rule's IoU far more than they change B's lead over E.

![F minus E by configuration, synthetic](synthetic/figures/f_vs_e.png)

*Figure 2. F minus E by synthetic configuration. The right panel gives the equal-FDR differences on a coarser threshold grid than Table 3, so use Table 3 below FDR 0.05.*

## 4. Realistic benchmark results

**Table 5. RG benchmark, no gate.**

| Rule | IoU | Recall | Precision | Empirical FDR | TPR | Document FPR |
|---|---:|---:|---:|---:|---:|---:|
| A: every token | 0.538 [0.533, 0.543] | 1.000 | 0.538 | 0.462 | 1.000 | 1.000 |
| B: π > 0.5 | 0.510 [0.495, 0.524] | 0.605 | 0.801 | 0.151 | 0.758 | 0.220 |
| C: π > 0.67 | 0.454 [0.438, 0.468] | 0.503 | 0.860 | 0.094 | 0.670 | 0.095 |
| C: π > 0.8 | 0.399 [0.384, 0.413] | 0.423 | 0.907 | 0.056 | 0.597 | 0.038 |
| C: π > 0.9 | 0.330 [0.316, 0.344] | 0.340 | 0.941 | 0.031 | 0.522 | 0.020 |
| D: max E[IoU] | 0.534 [0.520, 0.547] | 0.684 | 0.756 | 0.185 | 0.761 | 0.318 |
| E: q = 0.05 (existing) | 0.337 [0.321, 0.351] | 0.356 | 0.926 | 0.035 | 0.467 | 0.000 |
| E: q = 0.10 | 0.378 [0.362, 0.393] | 0.426 | 0.871 | 0.068 | 0.522 | 0.020 |
| E: q = 0.20 | 0.405 [0.390, 0.418] | 0.514 | 0.778 | 0.133 | 0.597 | 0.038 |
| F: q = 0.05 | 0.338 [0.322, 0.353] | 0.356 | 0.930 | 0.033 | 0.466 | 0.000 |
| F: q = 0.10 | 0.385 [0.369, 0.400] | 0.423 | 0.890 | 0.057 | 0.522 | 0.020 |
| F: q = 0.20 | 0.434 [0.418, 0.448] | 0.503 | 0.842 | 0.094 | 0.596 | 0.038 |
| WISER, defaults | 0.150 [0.141, 0.159] | 0.153 | 0.939 | 0.027 | 0.445 | 0.045 |
| WISER, tuned in the existing benchmark (target 0.1) | 0.307 [0.293, 0.319] | 0.324 | 0.915 | 0.044 | 0.520 | 0.030 |

**IoU alone is misleading here.** Every watermarked document is at least half watermarked, so selecting every token already scores 0.538. D does no better (−0.005 [−0.018, 0.008]). D's lead over B (+0.024) comes from documents with little evidence, where large guesses are rewarded by the high watermarked share. With the gate at α = 0.05 the lead is no longer significant (+0.003 [−0.000, 0.005]). It is absent from the synthetic experiment.

At the same FDR of 0.094, C at π > 0.67 scores 0.020 [0.016, 0.024] above F at q = 0.20. This confirms the ordering in Table 3 using only settings fixed in advance.

![IoU against empirical FDR, RG benchmark](benchmark/figures/pareto_iou_fdr.png)

*Figure 3. Mean IoU against empirical FDR, RG benchmark, without and with the gate.*

### When the rules differ

Pooling by δ would mix strength with layout, so Figure 4 uses only the nine cases with one 128-token segment.

![Rule differences by effective strength](report_figures/regimes_by_strength.png)

*Figure 4. IoU differences against effective strength φ.*

- **Strength, F against E (q = 0.20).** No difference below φ ≈ 0.25, then a steady rise to +0.180 at φ = 0.76.
- **Strength, permissive against strict (B against E at q = 0.05).** The gap peaks at +0.340 near φ = 0.25. Very weak watermarks defeat both rules, and very strong ones satisfy both.
- **Strength, D against B.** D gains up to 0.063 on weak signals, for the reason given above, and nothing from φ = 0.38.
- **Entropy.** Neither experiment varies text entropy. Prevalence is the closest proxy, because low-entropy text leaves fewer tokens able to carry the mark; it acts here only through φ. The *posterior's* own uncertainty also predicts disagreement: in the third of documents where it is highest, B beats E (q = 0.05) by 0.172 (synthetic) and 0.374 (benchmark), against 0.037 and 0.018 in the third where it is lowest.

**Table 6. Dispersion at fixed strength** (prevalence 0.5, δ = 2, n = 256). "Best possible cut" uses the true mask to choose $k$ in each document.

| Segments × length | E, q = 0.05 | B | D | F − E at q = 0.20 | E's FDR at q = 0.10 | Best possible cut | Every token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 256 (whole document) | 0.875 | 0.975 | 0.979 | −0.018 | 0.000 | 1.000 | 1.000 |
| 1 × 128 | 0.483 | 0.717 | 0.716 | +0.030 | 0.085 | 0.876 | 0.500 |
| 2 × 64 | 0.199 | 0.486 | 0.507 | −0.001 | 0.116 | 0.703 | 0.500 |
| 8 × 16 | 0.097 | 0.374 | 0.431 | −0.003 | 0.216 | 0.524 | 0.500 |

Dispersion hurts every rule. With eight 16-token segments, even the best possible cut barely beats selecting everything, so the posterior itself is the limit. Full-document watermarks are the one case where F is noticeably worse than E, because adding more tokens is then always right. F also loses 0.003 on the 8 × 16 layout.

### Inference against decision-making

Comparing methods at their own operating points confuses better inference with a looser error budget. Table 7 equalises empirical FDR. The inference rows keep rule E and swap WISER for the Bayesian posterior; the decision rows keep the posterior and swap the rule.

**Table 7. IoU gain at equal empirical FDR.**

| Change | Synthetic | RG benchmark |
|---|---:|---:|
| Inference: WISER (defaults) → Bayes with E | +0.072 [0.053, 0.090] at FDR 0.052 | +0.167 [0.153, 0.184] at FDR 0.027 |
| Inference: WISER (tuned) → Bayes with E | not available | +0.045 [0.036, 0.054] at FDR 0.044 |
| Decision: E → F, FDR 0.05 | +0.004 [0.003, 0.008] | +0.013 [0.009, 0.016] |
| Decision: E → threshold, FDR 0.05 | +0.016 [0.002, 0.031] | +0.028 [0.018, 0.037] |
| Decision: E → F, FDR 0.10 | +0.023 [0.015, 0.033] | +0.042 [0.036, 0.049] |
| Decision: E → threshold, FDR 0.10 | +0.049 [0.038, 0.062] | +0.063 [0.055, 0.073] |

- **At FDR 0.05, inference matters most.** The fairest comparison, against tuned WISER, shows a smaller gain (0.045) than the default-WISER comparison suggests (0.167).
- **At FDR 0.10, the rule matters about as much.** No WISER setting reaches that FDR, so inference cannot be compared there.
- **Detection improves too.** With both methods at the same calibrated document FPR of 0.05, the Bayes factor detects more watermarked documents than WISER: +0.090 [0.069, 0.112] synthetic, +0.229 [0.211, 0.247] benchmark at n = 256, +0.031 [0.011, 0.054] at n = 1,024.
- **Remaining headroom.** The best possible cut scores 0.713 and 0.784, against 0.556 and 0.563 for the best single threshold chosen in hindsight. Those ceilings need the truth, so no real rule will reach them. The rest of the gap to 1 can only come from better inference.

## 5. Statistical calibration

### Does Bayesian FDR give empirical FDR control?

**Table 8. Rule E: nominal q against what happened.** "Given a selection" covers watermarked documents with at least one token selected: the average FDR the posterior promised, then the FDP that occurred.

| q | Synthetic: FDR | Given a selection | Tokens pooled | Benchmark: FDR | Given a selection | Tokens pooled |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.013 | 0.009 → 0.024 | 0.022 | 0.007 | 0.010 → 0.020 | 0.011 |
| 0.05 | 0.055 | 0.048 → 0.087 | 0.093 | 0.035 | 0.047 → 0.074 | 0.061 |
| 0.10 | 0.105 | 0.098 → 0.155 | 0.168 | 0.068 | 0.093 → 0.129 | 0.123 |
| 0.20 | 0.200 | 0.198 → 0.274 | 0.295 | 0.133 | 0.180 → 0.222 | 0.231 |

**The near-nominal pooled FDR comes from two errors that offset each other.** Many watermarked documents yield no selection and contribute an FDP of 0 (37% synthetic and 53% benchmark at q = 0.05). Those that do yield one have an FDP 1.2 to 1.8 times what the posterior promised for q of 0.05 or more. At q = 0.10, FDR by configuration runs from 0.015 to 0.172 (synthetic) and from 0 to 0.216 (benchmark).

![Nominal against empirical FDR, synthetic](synthetic/figures/fdr_calibration.png)

![Nominal against empirical FDR, RG benchmark](benchmark/figures/fdr_calibration.png)

*Figure 5. Nominal against empirical FDR for E and F. Top: synthetic. Bottom: RG benchmark. Right panels: FDP given a selection lies above the diagonal.*

### Is the cause miscalibration or misspecification?

The posterior computation matches brute-force enumeration, so numerical error is not the cause. The remaining explanation is that the documents differ from the model's prior. Two mismatches are visible.

**The model merges nearby segments.** Figure 6 keeps the configurations where E selects often enough to judge. All five with several segments are overconfident by 0.055 or more. No single-segment one exceeds 0.039, including one with a segment of only 40 tokens. In the two- and three-segment layouts shown, 14% to 36% of false positives fall more than 10 tokens inside a gap between segments. The prior expects segments of about 100 tokens, so it treats a short unwatermarked gap as part of the surrounding watermark. With 8 × 16-token segments, tokens given π > 0.9 average 0.95, yet only 55% are watermarked.

![Posterior overconfidence by segment layout](report_figures/overconfidence_by_segment.png)

*Figure 6. Realised FDP minus the posterior's own BFDR, averaged over all watermarked documents with empty masks counted as 0. Configurations where E selects in fewer than 20% of documents, and the fully watermarked one, are left out.*

![Example of merged segments](synthetic/figures/examples/example_rho0.4_K3_p0.45_r0.png)

*Figure 7. A document with three segments. The posterior stays high across the first gap, so most rules fill it.*

**The prior expects too much watermark.** Before seeing data it gives each token a 47.5% chance of being watermarked. In the synthetic experiment 25% of tokens in watermarked documents are, and π is too high in every bin (Figure 8). In the benchmark, where the share is 53%, π is too high above about 0.55 but too *low* below it: weak regions leave little evidence, so true tokens receive small probabilities.

![Posterior calibration, synthetic](synthetic/figures/marginal_calibration.png)

*Figure 8. Posterior probability against the observed watermark frequency, synthetic.*

This also affects D and F. The posterior predicts an IoU of 0.66 for D in both experiments; it achieves 0.55 and 0.53. A rule that optimises a miscalibrated expectation cannot deliver the optimum it computes.

### What does the global gate cost?

**Table 9. Effect of the gate.** IoU changes are for watermarked documents.

| Rule | Document FPR, synthetic: none / 0.05 / 0.01 | IoU change: 0.05 / 0.01 | Document FPR, benchmark: none / 0.05 / 0.01 | IoU change: 0.05 / 0.01 |
|---|---|---|---|---|
| B | 0.089 / 0.048 / 0.007 | −0.006 / −0.036 | 0.220 / 0.065 / 0.013 | −0.020 / −0.075 |
| C: π > 0.67 | 0.037 / 0.036 / 0.007 | −0.001 / −0.020 | 0.095 / 0.060 / 0.013 | 0.000 / −0.029 |
| C: π > 0.8 | 0.013 / 0.013 / 0.007 | 0 / −0.007 | 0.038 / 0.035 / 0.013 | 0 / −0.006 |
| D | 0.075 / 0.048 / 0.007 | −0.005 / −0.037 | 0.318 / 0.065 / 0.013 | −0.041 / −0.101 |
| E or F, q = 0.05 | 0.002 / 0.002 / 0.002 | 0 / 0 | 0 / 0 / 0 | 0 / 0 |
| F, q = 0.20 | 0.013 / 0.013 / 0.007 | 0 / −0.010 | 0.038 / 0.035 / 0.013 | 0 / −0.009 |

- **A strict rule already acts as a gate.** Every watermarked document in which E or F (q ≤ 0.20) selects something also passes at α = 0.05.
- **The gate is essential for B and D.** D flags 12.5% of null documents at n = 256 and 51% at n = 1,024. The prior explains this: it gives a wholly unwatermarked document a probability of 16% at 256 tokens but only 0.4% at 1,024, so D expects some watermark in a long document. D is therefore not safe ungated.
- **The masks given up at α = 0.05 are poor.** Those B loses had an average IoU of 0.26 and an FDP of 0.30 to 0.37.
- **The gate holds its level.** On 4,000 fresh null documents per length, the α = 0.05 gate rejected 4.7% to 5.6% and the α = 0.01 gate 1.0% to 1.2%.

![Document-level detection, RG benchmark](benchmark/figures/detection_power.png)

*Figure 9. Detection rates for the Bayes-factor gate and WISER at matched document FPR, RG benchmark.*

## 6. Numerical validation

**Ranked search against exhaustive search.** D and F were compared with the exact best mask among all $2^n$, for 1,800 documents of 8 to 12 tokens.

| | Checks | Global optimum found | Largest loss in E[IoU] |
|---|---:|---:|---:|
| D | 1,800 | 100% | 0 |
| F, study prior | 5,400 | 99.96% | 0.0001 |
| F, frequent change points (h = 0.1) | 5,400 | 99.52% | 0.0061 |

Mean true IoU was the same to within 0.0002. The small number of draws matters more than the ranking: with 256 draws, D lost up to 0.108 expected IoU in one document.

**Monte Carlo convergence** (256 draws against 32,768, 400-token documents).

| Rule | Same mask | Mean loss in E[IoU] | Largest loss | Mean absolute change in true IoU |
|---|---:|---:|---:|---:|
| F, q = 0.05 | 96.7% | < 0.0001 | 0.001 | 0.0003 |
| F, q = 0.20 | 81.3% | 0.0001 | 0.012 | 0.004 |
| D | 62.9% | 0.0005 | 0.063 | 0.009 |

256 draws are enough for F. D's optimum is flat: the mask often changes but the objective hardly does. D's sampling noise is about as large as its 0.005 deficit against B in Table 1. If D is used, 1,024 or more draws are advisable.

![Monte Carlo convergence](checks/figures/mc_convergence.png)

*Figure 10. Convergence with the number of posterior draws. The vertical line marks the 256 used here.*

**Computational cost** (median per document).

| Tokens | Inference | Extra for D and F | Overhead | WISER |
|---:|---:|---:|---:|---:|
| 256 | 14.2 ms | 2.4 ms | 17% | 0.08 ms |
| 400 | 23.9 ms | 4.5 ms | 19% | 0.10 ms |
| 1,024 | 79.0 ms | 31.8 ms | 40% | 0.15 ms |

B, C and E need no draws and avoid the overhead.

**Integrity checks.** Re-derived masks match the stored benchmark for all 3,000 documents and all eight stored operating points. The plotting and analysis code was edited after the benchmark ran; rebuilding every table with the current code gave identical files. All 144 tests pass.

## 7. Limitations

- **No real text.** Tokens are independent and γ is known exactly. Repeated contexts, text entropy and editing are not represented.
- **Pooled numbers depend on the case mix.** They average over the chosen configurations. In the benchmark, positions are fixed and at least half of each watermarked document is watermarked.
- **One prior.** Segment length, strength prior and $P(\varphi=0)$ were not varied, so the misspecification evidence is an association, not an ablation. Segment count and gap length change together in these designs.
- **Post hoc choices.** The 0.8 cut-off, the 0.02 IoU margin and several comparisons, including threshold against F at equal FDR, were chosen after seeing the results.
- **No rule controls FDR in every regime.** With π > 0.8, FDR reaches 0.155 in the worst synthetic configuration and 0.294 in the worst benchmark one (8 × 16 tokens). The existing detector reaches 0.098 and 0.149.
- **Exhaustive checks are small.** At 12 tokens or fewer, optimal masks are nearly always a single block. They say little about long documents with several segments.
- **WISER is our own implementation.** The authors' code was unavailable. "WISER calibrated to α = 0.05" gives the same masks as WISER's defaults in both experiments, so it is not listed separately.

**Outside evidence.** A separate study of language-model text, in the `localised_watermarking_evaluations` repository, used a different Bayesian model and reached the same ordering. At equal precision, a per-token cut-off reached IoU 0.43 against 0.37 for rule E's average-null-probability constraint (development data). Maximising expected IoU scored 0.571 against 0.577 for a cut-off. It also shows what simulation hides: a similar gate at a nominal 5% flagged 6.1% of unwatermarked documents under the benchmark's key, against 5.1% averaged over fresh keys. See `results/bayes/unified/report.md` there.

## 8. Conclusions and recommended decision rule

**Which differences matter?**

| Comparison | IoU difference, synthetic / benchmark | Significant? | Worthwhile (≥ 0.02)? |
|---|---|---|---|
| Threshold over E, equal FDR 0.10 | +0.049 / +0.063 | Yes | **Yes** |
| F over E, equal FDR 0.10 | +0.023 / +0.042 | Yes | **Yes** |
| Bayes over WISER, equal FDR ≈ 0.05 | +0.072 / +0.045 (tuned WISER) | Yes | **Yes** |
| F over E, q = 0.20 | +0.051 / +0.029 | Yes | **Yes** |
| Threshold over F, equal FDR 0.10 | +0.026 / +0.021 | Yes | Borderline |
| F over E, q = 0.10 | +0.012 / +0.007 | Yes | No, except on strong watermarks (up to +0.06) |
| F over E, q = 0.05 | +0.002 / +0.001 | Yes | No |
| D over B, gated at α = 0.05 | −0.004 / +0.003 | No | No |

**Recommendation.** Use the gate at α = 0.05 with a fixed posterior threshold, chosen by how costly a false accusation is:

| Priority | Rule (with the gate) | Synthetic: IoU / FDR / document FPR | Benchmark: IoU / FDR / document FPR |
|---|---|---|---|
| **Default** | **C: π > 0.8** | **0.495 / 0.074 / 0.013** | **0.399 / 0.056 / 0.035** |
| More coverage | C: π > 0.67 | 0.534 / 0.119 / 0.036 | 0.453 / 0.092 / 0.060 |
| Highest IoU | B: π > 0.5 | 0.547 / 0.172 / 0.048 | 0.490 / 0.128 / 0.065 |
| Fewest false discoveries | F: q = 0.05 | 0.451 / 0.052 / 0.002 | 0.338 / 0.033 / 0.000 |

- **Why a threshold.** At FDR 0.05 and above it is at least as accurate as F. It needs no sampling, and its meaning is simple: every selected token is at least 80% likely to be watermarked under the model.
- **If the rule must state a Bayesian FDR level, use F instead of E.** It lowers FDR at almost no cost in recall and loses noticeable IoU only on fully watermarked documents. Report q as a model-based level, not as empirical FDR control.
- **Do not use D without the gate.** With the gate, it offers nothing over B.

**Next steps.** Improving the posterior is likely to pay more than refining the rule. The first candidate is a prior that allows short unwatermarked gaps, since gaps explain the worst FDR failures. The default threshold should then be confirmed on language-model text that nobody has inspected.

## Reproducing this report

```sh
python3 results/decision_study/report_analysis.py
```

This rebuilds [`report_tables/`](report_tables/) and [`report_figures/`](report_figures/) from the saved results and the cached posteriors in `.cache/decision_study`, without rerunning inference. That cache is not stored in Git, so on a new clone run the two `decision-study` commands in the [README](../../README.md#decision-rule-study) first. All other numbers come from [`synthetic/tables/`](synthetic/tables/), [`benchmark/tables/`](benchmark/tables/) and [`checks/`](checks/).
