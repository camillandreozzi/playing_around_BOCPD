# Bayesian localization of red–green watermark regions

Offline Bayesian changepoint inference and causal Bayesian online changepoint detection, compared with **WISER** and **AOL / Aligator** on simulated soft red–green evidence. No text, keys, hashing contexts, LLM access, or model downloads are needed. The original derivations in [`docs/`](docs/) are preserved.

All four methods receive the same binary green-token indicators. Operating points are chosen on separate calibration documents and frozen before evaluation. Primary outcomes are region intersection-over-union (IoU) and empirical false discovery rate (FDR).

## Run

Python 3.10+ with NumPy, SciPy, and Matplotlib is required; tests use pytest.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
watermark-benchmark run --config configs/smoke.json --output results/my-smoke
```

With dependencies installed, run directly from the checkout:

```sh
python3 scripts/run_benchmark.py run --config configs/smoke.json --output results/my-smoke
# Use the included frozen hazard selection for a fresh comparison:
python3 scripts/run_benchmark.py run --config configs/hazard_comparison.json --output results/my-hazard-comparison
# Or repeat the separate selection experiment:
python3 scripts/run_benchmark.py hazard-study --config configs/hazard_study.json --output results/my-hazard-study
# To compare using this new study, set online_selection in your comparison config
# to results/my-hazard-study/selected_online.json before running it.
python3 scripts/run_benchmark.py run --config configs/representative.json --output results/my-representative
python3 scripts/run_benchmark.py run --config configs/standard.json --output results/my-standard
python3 scripts/run_benchmark.py plot --output results/my-representative
```

Use a new output directory for each run. `--replicates N` overrides evaluation documents per case, leaving calibration unchanged. If the home cache is unwritable, set `MPLCONFIGDIR` and `XDG_CACHE_HOME` to writable directories.

| Configuration | Cases | Evaluation documents per case | Calibration documents per length |
|---|---:|---:|---:|
| `smoke.json` | 10 | 5 | 10 null + 20 signal |
| `representative.json` | 15 | 200 | 100 null + 200 signal; original fixed-hazard run |
| `hazard_comparison.json` | 15 | 200 | Same baseline calibration; online settings imported from hazard study |
| `standard.json` | 74 | 200 | 100 null + 200 signal |

The main comparison is now `hazard_comparison.json`: **3,000 fresh evaluation documents**, with online parameters frozen by the separate hazard study. The other three methods use 600 calibration documents. The hazard study uses another 632 calibration and 832 validation documents. All splits have distinct simulation seeds. The earlier fixed-hazard comparison is retained in `results/representative/`. Each comparison shares evaluation documents across four methods and four targets, giving 48,000 measurement rows. The standard sweep is configured but has not been run. The smoke suite is a workflow check with too little calibration data for reliable low-error estimates.

## Results and figures

The main [numerical summary](results/hazard_comparison/summary.txt) and [aggregate CSV](results/hazard_comparison/summary.csv) compare the selected online hazard family with Bayesian offline, WISER, and AOL. Figures are PNG/PDF with corresponding CSV data in [`results/hazard_comparison/figures/`](results/hazard_comparison/figures/). The previous fixed-hazard run remains in [`results/representative/`](results/representative/).

For a central region covering half the document, prevalence .5, boost 2, and calibration target .05, the fresh test results (200 documents per length) are:

| Length | Method | Region IoU | Region FDR |
|---:|---|---:|---:|
| 256 | Bayesian offline | 0.4830 | 0.0369 |
| 256 | Bayesian online (selected hazard) | 0.1260 | 0.0882 |
| 256 | WISER | 0.3049 | 0.0308 |
| 256 | AOL / Aligator | 0.1405 | 0.0041 |
| 1,024 | Bayesian offline | 0.8229 | 0.0125 |
| 1,024 | Bayesian online (selected hazard) | 0.1992 | 0.0175 |
| 1,024 | WISER | 0.5865 | 0.0310 |
| 1,024 | AOL / Aligator | 0.3296 | 0.0019 |

The selected online model still exceeds the .05 target in the length-256 central-region case. Selection was based on pooled validation performance, not on these test cases. The earlier comparison used different evaluation seeds, so its numerical differences are not paired treatment effects. The hazard study includes a paired fixed-100 control for the duration comparison.

Null and short-region controls at target .05:

| Scenario | Method | Region IoU | Region FDR |
|---|---|---:|---:|
| null, n=1,024 | Bayesian offline | 1.0000 | 0.0000 |
| null, n=1,024 | Bayesian online (selected hazard) | 0.9950 | 0.0050 |
| null, n=1,024 | WISER | 0.9850 | 0.0150 |
| null, n=1,024 | AOL / Aligator | 1.0000 | 0.0000 |
| short, n=256 | Bayesian offline | 0.0970 | 0.1492 |
| short, n=256 | Bayesian online (selected hazard) | 0.0180 | 0.1402 |
| short, n=256 | WISER | 0.0271 | 0.0611 |
| short, n=256 | AOL / Aligator | 0.0132 | 0.1110 |

The selected online variant has low all-null discovery probability in this test, but still struggles to localize alternating 16-position regions. Its short-region FDR is .1402; the pooled selection criterion does not provide per-scenario FDR control. Full uncertainties, delays, and misses are in the summary CSV.

![Region IoU and FDR across prevalence and boost](results/hazard_comparison/figures/heatmaps_n256.png)

![Localization of the predetermined length-1024 example](results/hazard_comparison/figures/localization_n1024.png)

| Artifact | Contents |
|---|---|
| `replicates.csv` | Paired metrics, seeds, selected parameters, false-positive counts, inference times |
| `summary.csv` / `summary.txt` | Means, bootstrap intervals, pooled mFDR, FPR, delay and misses |
| `calibration_selected.csv` | Frozen operating points for each method, length, gamma, and target |
| `calibration_candidates.csv` | Comparator search scores and imported online choices; full online search is in the hazard study |
| `calibration_sequences.csv` | Calibration seeds and generating scenarios |
| `metadata.json` | Configuration, source hashes, references, versions, git state, preparation/calibration times |
| `example_*.npz` | Replicate-zero observations, truth, posterior estimates, AOL scores and coverage, four masks |
| `figures/localization_n*` | Evidence, true regions, posterior means, and selections |
| `figures/changepoints_n*` | Bayesian boundary probabilities |
| `figures/iou_fdr.*` | Observed IoU–FDR curves with bootstrap intervals |
| `figures/heatmaps_n*` | Region IoU/FDR across prevalence and boost |
| `figures/runtime.*` / `figures/online_delay.*` | Inference time and causal delay/miss rates |

Examples always use replicate zero, with calibration target 0.05 when available. Heatmaps require multiple prevalences and boosts, so the smoke suite omits them. Runtime excludes shared evidence-table preparation, calibration, simulation, file I/O, summaries, and plotting. Bayesian offline posteriors and AOL scores are timed once per document. Online posteriors are timed once per distinct hazard and reused across targets sharing that hazard; selection overhead is added. An abstaining operating point needs only an empty mask; its reported time excludes unused inference, even though the benchmark computes scores for other operating points and diagnostics. Python/NumPy timings are implementation measurements, not a speed comparison against the authors' compiled software.

## Decision-rule study

The offline posterior gives every token a probability of being watermarked. A decision rule turns those probabilities into a selected region. This study keeps the posterior fixed and compares six rules on 1,800 synthetic and 3,000 benchmark documents, with WISER as a reference. See the **[full report](results/decision_study/report.md)**.

**Recommended rule:** test the document with the Bayes-factor gate at level 0.05, then select every token with posterior probability above 0.8. `detect_offline` still uses the existing rule: the largest set whose posterior FDR is at most 0.05.

| | Synthetic: existing | Synthetic: recommended | Benchmark: existing | Benchmark: recommended |
|---|---:|---:|---:|---:|
| Region IoU | 0.449 | **0.495** | 0.337 | **0.399** |
| Region FDR | 0.055 | 0.074 | 0.035 | 0.056 |
| Unwatermarked documents flagged | 0.2% | 1.3% | 0.0% | 3.5% |

- **Thresholding the posterior gives the best localization at equal error.** At region FDR 0.10, it scores 0.049 (synthetic) and 0.063 (benchmark) higher IoU than the existing rule.
- **Maximizing expected IoU under the same posterior FDR limit** also beats the existing rule, but by 0.002 IoU or less at 0.05. The gain reaches 0.029 to 0.051 at 0.20.
- **Posterior FDR is not empirical FDR.** When the existing rule selects anything in a watermarked document, 7% to 9% of its selection is false on average, against a nominal 5%. The gap is largest with several watermarked segments.

The 0.8 cutoff was chosen after seeing these results, so confirm it on new documents. Both experiments are simulations with no language-model text.

![IoU against empirical FDR by decision rule, benchmark](results/decision_study/benchmark/figures/pareto_iou_fdr.png)

```sh
python3 scripts/run_benchmark.py decision-study --config configs/decision_synthetic.json --output results/my-decision-synthetic
python3 scripts/run_benchmark.py decision-study --config configs/decision_benchmark.json --output results/my-decision-benchmark
python3 scripts/run_benchmark.py decision-checks --config configs/decision_checks.json --output results/my-decision-checks
# Rebuild the report's extra tables and figures from the saved results and cached posteriors:
python3 results/decision_study/report_analysis.py
```

## Algorithms and source fidelity

| Method | Evidence and decision | Causal in this benchmark? |
|---|---|---|
| Bayesian offline | Exact partition averaging, posterior expected-FDP selection | No |
| Bayesian online | Full run-length filtering, immediate posterior thresholding | Yes |
| WISER | Null-calibrated block screening, contiguous components, endpoint refinement | No |
| AOL / Aligator | Dyadic sleeping experts, bidirectional circular aggregation, score thresholding | No |

### WISER

[`wiser.py`](src/bocpd_watermark/wiser.py) independently implements the procedure in [Section 4 and Appendix A of the WISER paper](https://arxiv.org/html/2509.21160v2#A1). The paper's linked author repository was unavailable when checked on December 7, 2026, so author-code parity is not claimed.

For binary scores, the maximum-block-sum null quantile is computed exactly using products of binomial CDFs, including the final partial block. Selection uses strict exceedance. Adjacent selected blocks form components; short components are discarded. Endpoint search maximizes the sum of `G - gamma - rho * estimated_elevation` over admissible intervals.

Implementation conventions:

- Intervals are zero-based and half-open. Block size is `ceil(block_factor * sqrt(n))`, clipped to `[1,n]`.
- The minimum run contains `ceil(c * sqrt(log(n)))` blocks. Connected components follow the prose definition, resolving inconsistencies in the merging pseudocode; isolated and terminal components are handled explicitly.
- Endpoint windows are centered on screened token boundaries, expanded by `ceil(C * log(n) * b)`, and clipped to the document.
- Elevation is estimated over the union of expanded components, consistent with Section 4, without double-counting overlaps. Nonpositive estimated elevation yields no selections.
- Partial final blocks face the same sum threshold as full blocks; refinement need not reach the document end when a partial block fails screening.

Standalone defaults are `block_factor=1`, `screen_level=0.05`, `c=C=0.1`, and `rho=0.5`. These are this implementation's settings, not recovered author-code defaults. Benchmark settings are independently selected from the grid below. Screen level controls null block exceedance, not region FDR after refinement. No theorem for continuous pivots is asserted for this discrete simulation.

### AOL / Aligator

[`aligator.py`](src/bocpd_watermark/aligator.py) ports the red–green `MarylandAligator` path of the [authors' implementation at commit `87cab921`](https://github.com/XuandongZhao/llm-watermark-location/tree/87cab921dc5fcdef62ce3b6410a791d387780d2e), associated with the [ACL paper](https://aclanthology.org/2025.acl-long.316/). Attribution and the MIT license are in [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt).

The port retains dyadic experts beginning at scale 32, squared-loss exponential weight updates with `B=1` and `sigma=0`, and forecasts made before each expert's current-observation update. It follows the released wrapper: circular starts spaced by `floor(n/30)`, averaging forward and reverse forecasts, then undoing rotations and averaging across starts. This produces approximately 30 starts. The standalone threshold is 0.65, with strict `score > threshold` selection.

NumPy batches rotations. A checked-in numerical fixture was generated by compiling the authors' C++ core and comparing both directions to this port. Tests also check rotation alignment and pre-update forecasting. Undefined short-input behavior is resolved with stride at least one; uncovered positions contribute no vote, receive the known null mean if every pass lacks coverage, and cannot be selected. The circular/bidirectional algorithm uses future observations and is **offline**, despite its online-learning building block.

## Separate online hazard experiment

Run `hazard-study` before the final comparison. Its output is in [`results/hazard_study/`](results/hazard_study/), with a [numerical summary](results/hazard_study/summary.txt), [family ranking](results/hazard_study/family_ranking.csv), and [frozen online settings](results/hazard_study/selected_online.json).

The prespecified grid has 37 configurations:

| Family | Duration model and grid |
|---|---|
| Constant | Geometric duration; means 16, 32, 64, 100, 128, 256, 512, 1024 |
| Minimum duration | `L = minimum - 1 + Geometric(p)`; means 32/128/512 × minimum 4/8/16 |
| Negative binomial | `L = 1 + NB(shape,p)`, with NB counting failures; means 32/128/512 × shapes 2/8 |
| Discrete Weibull | `P(L >= r) = exp(-((r-1)/scale)^shape)`; scales 32/128/512 × shapes .5/2; scale is not mean |
| Geometric mixture | Short means 16/32 × long means 256/512 × short-component weights .25/.75 |

In every case `H(r) = P(L=r | L>=r)`, where r is the previous observed run length. Position zero begins a new regime, consistently with the existing filter. The mixture hazard weights its components by survival to age r; it is not a fixed weighted average of component hazards. All five models preserve causality and the same emission prior. The more substantial state-specific-duration and online hazard-learning extensions are outside this experiment.

1. **Calibration:** per length, use 100 null and 216 signal documents. The signal panel covers all 36 layout/prevalence/boost combinations exactly six times. For each family and target, select the duration configuration and posterior threshold maximizing IoU subject to both calibration signal FDR and null discovery probability being at most the target. Include abstention. The old `h=.01` gets its own threshold-calibrated control.
2. **Validation:** evaluate frozen choices on another 200 null and 216 signal documents per length. Choose one family at the primary target .05, maximizing pooled signal IoU subject to pooled signal FDR and null discovery probability being at most .05. Lengths have equal weight. If no family qualifies, abstain. The fixed-100 control is reported but does not participate separately in family selection. Keep the chosen family's already-calibrated parameters at every target; do not refit on validation.
3. **Final comparison:** freeze the resulting JSON artifact, retain the other methods' original calibration seed, and evaluate all four methods on 3,000 documents with a new evaluation seed. The benchmark checks the Bayesian configuration, core source hashes, and coverage of all requested lengths/targets before accepting the artifact.

The selected family is **constant hazard**. At target .05, the frozen settings are:

| Document length | Expected duration | Hazard | Posterior selection threshold |
|---:|---:|---:|---:|
| 256 | 256 | 0.00390625 | 0.975 |
| 1,024 | 1,024 | 0.00097656 | 0.995 |

Pooled validation uses 432 signal and 400 null documents:

| Family | Signal IoU | Signal FDR | Null discovery probability | Meets .05 constraints? |
|---|---:|---:|---:|---|
| constant | 0.1102 | 0.0497 | 0.0000 | Yes |
| minimum | 0.0851 | 0.0532 | 0.0150 | No |
| negative_binomial | 0.1130 | 0.0520 | 0.0025 | No |
| weibull | 0.1144 | 0.0575 | 0.0025 | No |
| mixture | 0.1011 | 0.0483 | 0.0000 | Yes |

The fixed-hazard control (expected duration 100), with thresholds calibrated on the same split, has signal IoU **0.0691**, signal FDR **0.0525**, and null discovery probability **0.0125**.

The selected constant model barely satisfies the empirical .05 signal-FDR cutoff; negative-binomial and Weibull models have slightly higher IoU but fail that cutoff. Their uncertainty intervals overlap substantially. This is a selection under a specified rule, not evidence that constant hazards are universally superior.

![Hazard-family validation results](results/hazard_study/figures/family_comparison.png)

![Calibrated hazard functions](results/hazard_study/figures/hazard_curves.png)

Validation intervals are document-bootstrap intervals conditional on fitted calibration choices. Validation selects the family, so its winning score is not an unbiased final test estimate. Error constraints are empirical and pooled; neither per-scenario nor population FDR control is guaranteed. The online method receives an additional model-selection budget, and Bayesian offline retains its original constant-duration prior. This is a comparison of the selected online variant with the existing comparators, not a matched-duration-prior ablation. Inference runtimes exclude the separate hazard search.

The batched filter accelerates the study only. Final online inference uses the canonical streaming implementation, with precomputed hazard values. Tests compare both filters and check nonconstant-duration inference against exhaustive tiny-partition calculations.

## Independent calibration

In the original fixed-hazard benchmark, all four methods use the same separate calibration documents for each `(length, gamma)`. In the main hazard comparison, Bayesian offline, WISER, and AOL retain this calibration, while online choices are imported unchanged from the separate study. All calibration seeds are distinct from final evaluation. The fixed signal panel cycles through 36 combinations of layouts `single`, `multiple`, `short`, and `full`, prevalences 0.25/0.5/1, and boosts 0.5/1/2. Counts not divisible by 36 truncate the final cycle; exact scenarios are recorded in the manifest.

For each requested `level`, choose the candidate with highest mean signal-case region IoU subject to **both** mean signal-case FDP and all-null probability of any discovery being at most `level`. Ties favor lower signal FDP, then the earlier grid entry. Each method has an explicit abstention candidate. Choices are pooled across scenarios at a given length and gamma; they do not receive evaluation prevalence, boost, or boundaries. In a hazard-comparison run, online rows in `calibration_selected.csv` and `calibration_candidates.csv` are imported study choices: the full online search and its sequence manifest remain in the linked study directory. `metadata.json` embeds the selection artifact and its hash.

| Method | Candidate grid, in addition to abstention |
|---|---|
| Both Bayesian methods | Internal posterior levels: .001, .005, .01, .025, .05, .1, .2, .3, .5 |
| WISER | Block factors .5/1/2 × screen levels .01/.05/.2/.5/.9/.99 × rho .25/.5; fixed c=C=.1 |
| AOL | 21 equally spaced score thresholds from gamma to 1 |

**`level` in result files is the calibration FDR target, not necessarily a method's internal threshold.** API calls use supplied standalone parameters and do not calibrate automatically. Benchmark variants therefore differ from running either paper's defaults.

Calibration is empirical model selection on a finite sample. It gives no frequentist FDR guarantee on new documents, for each scenario, or under a different signal mixture. Evaluation data never select parameters; test FDR can exceed the calibration target. Calibration uncertainty is not included in evaluation bootstrap intervals.

## Statistical model

Let `theta[t]` indicate surviving watermark evidence and `G[t]` indicate a green token:

```text
theta[t] ~ Bernoulli(pi[t])
G[t] | theta[t]=0 ~ Bernoulli(gamma)
G[t] | theta[t]=1 ~ Bernoulli(q1)
q1 = sigmoid(logit(gamma) + delta)
```

Default `gamma=0.5`. This soft logit-boost formula assumes fixed pre-boost green probability mass gamma. It is an idealized evidence simulation with independent observations; repeated hashing contexts and language-model dependence are outside scope. `pi[t]` is positive inside source regions and zero outside. Green hits, realized watermark labels, and source regions are different objects.

The Bayesian algorithms estimate effective prevalence:

```text
phi[t] = pi[t] * (q1 - gamma) / (1 - gamma)
G[t] ~ Bernoulli(gamma + (1 - gamma) * phi[t])
phi(segment) ~ omega * point_mass(0) + (1-omega) * Beta(a0, b0)
```

Setting the derivations' screening threshold `tau=gamma` makes the screening variable exactly `G`. The benchmark needs no p-value randomization. Inference receives neither prevalence, boost, nor boundaries. `P(phi > phi_min)` concerns elevated regime evidence, not individually established watermark-bearing tokens.

Bayesian defaults are `a0=b0=1`, `omega=0.5`, hazard 0.01 (expected regime length 100), `phi_min=0.05`, and 64 quadrature nodes per interval. Offline inference averages over all partitions with log-space forward/backward recursions, then selects the largest set whose average posterior null probability is at most its internal level. Online inference maintains the full run-length distribution and selects the current position when its exceedance probability is at least `1-internal_level`; decisions are never revised.

Gauss–Jacobi quadrature is split at `phi_min`; evidence is cached by length and green count. The ordered-sequence likelihood has no binomial coefficient. Both recursions take O(n²) time after shared preparation, which takes O(n² Q) time and O(n²) storage. Online filtering has O(n) active states but shares the quadratic lookup. Full histories and kernels are optional O(n²) diagnostics. Causality does not imply bounded memory or faster execution.

## Metrics and uncertainty

```text
IoU = |selected intersect truth| / |selected union truth|  (1 if both empty)
FDP = false discoveries / max(discoveries, 1)
FDR estimate = mean(document FDP)
mFDR estimate = sum(false discoveries) / max(sum(discoveries), 1)
FPR = false discoveries / number of null positions  (undefined if none)
```

Primary metrics use the region mask; secondary metrics use realized token labels. FDR counts positions, not matched intervals. Recall is undefined for empty truth. All-null cases are reported separately: their FDR is the probability of any discovery, and empty-set IoU is not evidence of region recovery.

Onset delay is the distance from a region's start to its first selected position. Missed regions have undefined delay and a separate miss rate. Only Bayesian online delay represents causal latency. True boundaries are changes in generating prevalence, not fluctuations of token labels.

95% percentile bootstrap intervals use 1,000 resamples of independent evaluation documents, conditional on frozen calibration. A [0,0] interval after observing no errors does not establish zero population FDR.

## Python API

```python
import numpy as np
from bocpd_watermark import (
    AolConfig, BayesianConfig, SimulationConfig, WiserConfig,
    detect_aol, detect_offline, detect_online, detect_wiser, simulate,
)

sample = simulate(SimulationConfig(n=256), np.random.default_rng(7))
offline = detect_offline(sample.green, BayesianConfig())
online = detect_online(sample.green, BayesianConfig())
wiser = detect_wiser(sample.green, gamma=0.5, config=WiserConfig())
aol = detect_aol(sample.green, gamma=0.5, config=AolConfig())
print(wiser.intervals, aol.intervals)  # zero-based, half-open

# Explicit duration models are also available through the streaming API:
from bocpd_watermark.hazards import HazardConfig
online = detect_online(
    sample.green, BayesianConfig(region_level=0.025),
    hazard=HazardConfig(family="constant", mean=256),
)
```

Tests cover quadrature against numerical integration, exhaustive tiny-partition posteriors, online prefix invariance, simulator moments, exact WISER null quantiles and refinement objectives, Aligator reference parity, calibration selection constraints, disjoint seeds, and the end-to-end result schema.
