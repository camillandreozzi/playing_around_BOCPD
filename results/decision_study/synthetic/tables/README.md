# Tables

All rates are means over evaluation documents unless prefixed `micro_`.
Bootstrap intervals (`_low`, `_high`) are 95% percentile intervals over documents,
paired across methods within a group, conditional on the frozen calibration.

| File | Contents |
|---|---|
| `summary_pooled.csv` | per split (mixed / null), method and setting: macro means with CIs, micro metrics, metrics conditional on R > 0 |
| `summary_by_config.csv` | the same per configuration |
| `summary_by_factor.csv` | mixed documents, per level of each stratification factor |
| `summary_all_documents.csv` | mixed and null documents pooled (FDR over all documents) |
| `paired_differences.csv` | method_a minus method_b, paired bootstrap CIs; pooled mixed, per configuration, and null documents |
| `frontier_curves.csv` | E and F over a fine BFDR grid, T = posterior thresholding over a threshold grid; mean IoU, FDR, recall |
| `matched_fdr.csv` | best mean IoU with empirical FDR <= target for each family, and paired differences |
| `fdr_calibration.csv` | E, F and existing-detector rows of the pooled summary: nominal q against empirical FDR |
| `bfdr_reliability.csv` | posterior BFDR of the chosen set against realised FDP, binned (R > 0 only) |
| `marginal_calibration.csv` | posterior marginal pi against the empirical watermark frequency, binned |
| `detection.csv` | document-level FPR (null) and TPR (mixed), Wilson intervals; `wiser_randomised` mixes the two WISER screen levels bracketing alpha on the calibration nulls (expected rates, normal intervals) |
| `detection_differences.csv` | paired bootstrap of the TPR difference, Bayes-factor gate minus WISER (calibrated and randomised) |
| `roc.csv` | Bayes-factor and WISER detection curves on the evaluation documents (display only) |
| `reproduction_check.csv` | benchmark only: re-derived masks against the stored benchmark replicates |

Metric conventions: IoU(empty, empty) = 1 and F1(empty, empty) = 1; precision is
undefined (NaN) when R = 0 and is averaged over defined documents only;
FDP = FP / max(R, 1); FPR has the number of unwatermarked tokens as denominator.
Boundary metrics match true and predicted change points one-to-one within the
tolerance in `metadata.json` (Hungarian assignment); unmatched true boundaries
are `boundary_missed`, unmatched predicted ones `boundary_spurious`;
`boundary_f1 = 2 matched / (true + predicted)`, 1 when both are empty;
`boundary_mae` averages matched pairs only.
