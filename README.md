# Bayesian localization of red–green watermark regions

Offline Bayesian multiple-changepoint inference and causal Bayesian online
changepoint detection for **simulated soft red–green watermark evidence**.
Region recovery is evaluated using IoU and empirical FDR, with a SPOT adaptation
as a baseline. No text, watermark keys, hashing contexts, LLM access, or model
downloads are needed. Original derivations are preserved in [`docs/`](docs/).

## Run

Python 3.10+ with NumPy, SciPy, and Matplotlib is required; tests use pytest.
An editable installation exposes the `watermark-benchmark` command:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
watermark-benchmark run --config configs/smoke.json --output results/my-smoke
```

With dependencies already installed, run directly from the checkout:

```sh
python3 scripts/run_benchmark.py run --config configs/smoke.json --output results/my-smoke
python3 scripts/run_benchmark.py run --config configs/representative.json --output results/my-representative
python3 scripts/run_benchmark.py run --config configs/standard.json --output results/my-standard
python3 scripts/run_benchmark.py plot --output results/my-representative
```

Use a new output directory for each run; completed experiments are not
overwritten. `--replicates N` overrides the configured count. In headless
environments with an unwritable home cache, set `MPLCONFIGDIR` and
`XDG_CACHE_HOME` to writable cache directories.

| Configuration | Cases | Replicates per case | Purpose |
|---|---:|---:|---|
| `smoke.json` | 10 | 5 | All five layouts at both lengths |
| `representative.json` | 15 | 200 | Strength/prevalence heatmaps, length comparison, and layout controls |
| `standard.json` | 74 | 200 | Full layout × strength × prevalence × length sweep |

The representative suite contains **3,000 independent simulated documents**.
Each document is reused across four methods and four nominal levels, producing
48,000 measurements. All-null cases occur once per length rather than being
repeated for irrelevant strength/prevalence settings.

## Figures and numerical results

The included [readable numerical summary](results/representative/summary.txt) and
[aggregate CSV](results/representative/summary.csv) contain measured results.
See [`results/representative/figures/`](results/representative/figures/) for PNG
and PDF figures, accompanied by the plotted numerical values in CSV.

For a central region covering half the document, prevalence 0.5, boost 2,
and nominal level 0.05 (200 replicates per length):

| Length | Method | Region IoU | Empirical region FDR |
|---:|---|---:|---:|
| 256 | Bayesian offline | 0.4700 | 0.0382 |
| 256 | Bayesian online | 0.1205 | 0.0727 |
| 256 | SPOT estimated / oracle | 0.0059 | 0.3548 |
| 1,024 | Bayesian offline | 0.8951 | 0.0282 |
| 1,024 | Bayesian online | 0.2061 | 0.0153 |
| 1,024 | SPOT estimated / oracle | 0.0016 | 0.3946 |

At length 1,024, the offline IoU 95% bootstrap interval is [0.8827, 0.9074]
and its FDR interval is [0.0233, 0.0330]. Online intervals are
[0.1964, 0.2157] and [0.0116, 0.0193], respectively. The two SPOT variants
make identical selections here because both use the published fallback in all
200 replicates at level 0.05; these results characterize the binary adaptation,
not SPOT's original experimental setting.

The default model is less successful on alternating 16-position regions:
offline IoU/FDR are 0.1092/0.1541 and online values are 0.0235/0.2026.
For all-null documents of length 1,024, observed FDR is 0.015 offline, 0.120
online, and 0.690 for both SPOT adaptations. These controls show why nominal
posterior thresholds should not be interpreted as general frequentist FDR
guarantees. The full standard sweep is configured but has not been run; included
results cover the smoke and representative suites.

![Region recovery across prevalence and boost](results/representative/figures/heatmaps_n256.png)

| Artifact | Contents |
|---|---|
| `replicates.csv` | Paired per-document metrics, seeds, counts, runtimes, SPOT diagnostics |
| `summary.csv` | Means, 95% bootstrap intervals, pooled mFDR, delays, misses, fraction errors |
| `summary.txt` | Numerical table at nominal level 0.05, with separate null controls |
| `metadata.json` | Configuration, versions, source hashes, platform, git state, preparation time |
| `example_*.npz` | Predetermined replicate-zero observations, truth, estimates, and decisions |
| `figures/localization_n*.png` | Green/red evidence, true regions, posterior means, and selections |
| `figures/changepoints_n*.png` | Offline and online boundary probabilities |
| `figures/iou_fdr.png` | IoU–FDR curves with uncertainty intervals |
| `figures/heatmaps_n*.png` | Region IoU/FDR across prevalence and watermark strength |
| `figures/runtime.png` | Inference time versus sequence length |
| `figures/online_delay.png` | Online onset delay and missed-region fractions |

Heatmaps require multiple strengths and prevalences, so the smoke suite does not
produce them. Example sequences always use replicate zero, never outcome-based
selection. Runtime includes inference only: shared evidence-table preparation is
timed separately in metadata. Simulation, file I/O, bootstrap summaries, and
plotting are excluded. Bayesian posteriors are timed once and reused across
decision levels with selection overhead added; SPOT includes p-value conversion.

## Statistical model

Let `theta[t]` indicate surviving watermark evidence and `G[t]` indicate a green
token:

```text
theta[t] ~ Bernoulli(pi[t])
G[t] | theta[t]=0 ~ Bernoulli(gamma)
G[t] | theta[t]=1 ~ Bernoulli(q1)
q1 = sigmoid(logit(gamma) + delta)
```

Default `gamma=0.5`; `delta` is a soft logit boost. This formula assumes a fixed
pre-boost probability mass `gamma` on the green list. It is an idealized
evidence-level simulation, not a claim about every real language model.
Conditional observations are independent; repeated hashing contexts and
language-model dependence are outside the simulator.

`pi[t]` is positive within source regions and zero outside. The region mask,
realized watermark labels, and green hits are different: a green token need not
be watermarked, and a watermark-bearing token can be red.

The Bayesian model estimates **effective prevalence**:

```text
phi[t] = pi[t] * (q1 - gamma) / (1 - gamma)
G[t] ~ Bernoulli(gamma + (1 - gamma) * phi[t])
phi(segment) ~ omega * point_mass(0) + (1-omega) * Beta(a0, b0)
```

Setting the documentation's screening threshold `tau=gamma` makes its screening
variable exactly `G`. Bayesian inference needs no additional randomization and
receives neither prevalence, boost strength, nor boundaries. True regions stay
fixed as detector thresholds change, including when evidence is weak.
`P(phi > phi_min)` concerns elevated **regime** evidence, not individual token
watermark status.

| Parameter | Default |
|---|---:|
| Null green probability `gamma` | 0.5 |
| Beta prior `a0`, `b0` | 1, 1 |
| Null-regime prior mass `omega` | 0.5 |
| Changepoint hazard | 0.01 (expected regime length 100) |
| Effective-prevalence threshold `phi_min` | 0.05 |
| Region / changepoint nominal level | 0.05 / 0.05 |
| Quadrature nodes per interval | 64 |

Offline inference averages over all partitions using log-space forward/backward
recursions and selects the largest set whose average posterior null probability
is below the chosen level. Online inference maintains the complete run-length
distribution and selects the current position when its exceedance probability
is at least `1-level`. Decisions are immediate and never revised.

Gauss–Jacobi quadrature is split at `phi_min` to handle Beta endpoint
singularities and the posterior exceedance event. Segment sufficient statistics
are cached by length and green count. The ordered-sequence likelihood has no
binomial coefficient. Both reference recursions take O(n²) time after shared
preparation. Preparation takes O(n² Q) time and O(n²) lookup storage. Online
filtering has O(n) active states but shares that quadratic lookup. Full histories
and kernels are optional O(n²) diagnostics. Online means causal, not guaranteed
faster or bounded-memory.

## SPOT adaptation

SPOT receives the same evidence through calibrated randomized p-values:

```text
U[t] ~ Uniform(0,1), independently
p[t] = gamma * U[t]                       if G[t]=1
p[t] = gamma + (1-gamma) * U[t]            if G[t]=0
Y[t] = 1 - p[t]
```

Under the null, `p` is uniform. Randomization adds no information about which
green tokens actually carry watermark evidence. Seeds are saved and shared by
both SPOT variants and all nominal levels for a given document.

The implementation follows Algorithm 1 and Appendix C of
[Blanchet et al.](https://arxiv.org/html/2608.14906v2):

- Scan `u` from 0.005 to 0.98 with `max(20, ceil(3.5 log(n)^1.5))` points.
- Use `p < n^(-u)` and surrogate `(1-epsilon_hat)n^(-u)/max(tail_mass,1/n)`.
- Choose the smallest admissible `u`, with zero slack.
- Retain Appendix C's largest-`u` fallback and record every fallback.
- `spot_estimated` uses the simulation tail-count estimator at pivot threshold 0.85.
- `spot_oracle` receives the generating average prevalence (privileged information), not the realized label fraction.

The requested nominal level is used directly; the paper's `C/log(n)` form
corresponds to `C=level*log(n)`. The Appendix C minimum grid size is 20, whereas
the reference phase-transition notebook uses 10. Parameters are not selected on
test labels. The real-text optimal-weight fraction estimator is outside scope.

These are **red–green adaptations**, not reproductions of Gumbel-max experiments
or their guarantees. Binary observations have limited per-token discrimination;
randomization cannot create more informative extreme tails. The fraction
estimator can underestimate true prevalence substantially. Estimates, errors,
and fallback rates are reported. The fallback can select positions even when
the surrogate criterion fails, including under the global null. No gap filling
or span expansion is applied to SPOT's selections.

## Metrics and uncertainty

```text
IoU = |selected intersection truth| / |selected union truth|  (1 if both empty)
FDP = false discoveries / max(discoveries, 1)
FDR estimate = mean(FDP across documents)
mFDR estimate = sum(false discoveries) / max(sum(discoveries), 1)
```

Primary metrics use the **region mask**; secondary metrics use realized token
labels. FDR counts positions, not matched intervals. Recall is undefined for
empty truth. All-null cases are separate so their empty-set IoU does not inflate
recovery summaries.

Onset delay is the distance from a true region's start to its first selected
position. Missed regions have undefined delay and a separately reported miss
rate. Document-level delay averages detected regions only. Only the online
method's delay measures causal latency. True boundaries are changes in generating
prevalence, not every fluctuation of token labels.

95% percentile bootstrap intervals use 1,000 resamples of independent documents.
They quantify Monte Carlo uncertainty, not real-world generalization. A [0,0]
interval after observing no errors is not proof of zero population FDR.
Bayesian posterior levels and SPOT levels do not imply equal achieved
frequentist FDR; the benchmark reports observed FDR without test-set tuning.

## Python API

```python
import numpy as np
from bocpd_watermark import (
    BayesianConfig, OnlineDetector, SimulationConfig,
    detect_offline, detect_online, detect_spot, simulate,
)

sample = simulate(SimulationConfig(n=256), np.random.default_rng(7))
config = BayesianConfig()
offline = detect_offline(sample.green, config, diagnostics=True)
online = detect_online(sample.green, config)
spot = detect_spot(sample.green, gamma=config.gamma, seed=8)
print(offline.intervals)  # zero-based [start, end) intervals

stream = OnlineDetector(config)
for green in sample.green:
    decision = stream.update(int(green))
    # decision['selected'] is final for this position
```

`OnlineDetector` accepts a callable hazard taking the previous run-length vector.
An optional p-value supplied to `update` produces a predictable LAWS weighted
p-value; weights and adaptive kernels remain diagnostics. Without that p-value,
the weighted-p-value diagnostic is NaN. The first position has no changepoint
test and a NaN changepoint probability. In diagnostic run-length matrices,
column zero denotes run length one.

## Validation and references

Tests cover exhaustive partition enumeration, independent numerical integration,
quadrature convergence at length 1,024, posterior normalization, offline/online
prefix equivalence, adaptive kernels, causality, hazard endpoints, simulator
calibration, SPOT scan/fallback/ties, metric edge cases, and saved-results workflow.

- [Kirchenbauer et al., A Watermark for Large Language Models](https://proceedings.mlr.press/v202/kirchenbauer23a.html).
- [Blanchet et al., Optimal Watermark Localization in Mixed-Source Large Language Model Texts](https://arxiv.org/html/2608.14906v2).
- [SPOT reference experiments](https://github.com/SHL20/WatermarkLocalization).
- [Adams and MacKay, Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742).
- LAWS and the original Bayesian formulation: `docs/ref.bib` and `docs/main.tex`.
