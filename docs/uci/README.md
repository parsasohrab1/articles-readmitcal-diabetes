# Two internal checks, not clinical or external validation

Source: Clore, Cios, DeShazo & Strack (2014), [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Aggregate adaptations only. [Official archive](https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip) observed SHA-256 f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a; extracted CSV digest in audit.json. No patient IDs, raw files, weights or individual predictions distributed.

101,766 encounters; exclude dispositions 11, 13, 14, 19, 20, 21 before selecting the lowest remaining encounter ID per patient. This is a deterministic row selector, **not** known chronological order. 69,990 distinct patients, 6,285 with label <30. Covariates include stay/discharge information: not an admission-time model. No explicit hospital ID or encounter date for site/time evaluation. Repeated evaluation on historical data, not a prospective or untouched external test.

## Historical replay (not exact)

Ran the unmodified [ten-seed script](https://github.com/parsasohrab1/i-petro/blob/cd01fa03496b5bc62d9cf5f89858d2484c3597d2/research/s_mie_readmitcal/run.py) against the official CSV. [Replay](replay.json) vs [archive](https://github.com/parsasohrab1/i-petro/blob/cd01fa03496b5bc62d9cf5f89858d2484c3597d2/research/s_mie_readmitcal/results.json): logistic raw ECE 0.0052 vs 0.0053, HGB 0.0068 vs 0.0061; AUROC 0.6458 vs 0.6458 and 0.6503 vs 0.6502. Cohort size and prevalence agree. Cause of differences unresolved; historical environment not pinned. Script reported mixed dtype in payer_code, unused here. Vocabulary selected across splits; ci95 fields are seed-based half-widths on overlapping samples, **not** patient uncertainty. Neither this nor the separate five-seed variant at 96355c4 establishes manuscript-version identity.

## Train-only vocabulary audit

One deterministic random permutation (seed 0, same previously explored cohort). Split counts in [audit.json](audit.json) are rows and events for train/calibration/test respectively. Vocabulary, top-25 categories and scaling fit on training only. Post-hoc methods from this package fit on calibration only (global; not the historical subgroup experiment). Identity comparator uses unmodified predictions. Test-only diagnostics jointly fit intercept and slope against logits clipped at probabilities 1e-6 and 1−1e-6; near-unpenalized C=1e12. Ideal 0 and 1. Equal-width ECE at 5/10/15/20 bins is descriptive.

| Untouched scores | AUROC | Brier | Intercept | Slope |
|---|---:|---:|---:|---:|
| Logistic | .6520 | .07733 | −.271 | .894 |
| Histogram boosting | .6530 | .07676 | .109 | 1.065 |

Delta Brier = adjusted minus unmodified; values are estimate and 2.5/97.5 percentiles from 1,000 paired patient bootstrap draws of the fixed test set (one row per patient), conditional on fixed models. Platt and temperature intervals span zero in both models. Isotonic was worse here; exploratory, no multiplicity correction or equivalence claim. Logistic raw ECE alone varies from .0029 to .0067 depending on bins. No improvement, deployment or clinical utility established.

![Raw reliability](reliability.svg)

15 equal-width bins; raw_bins = mean predicted, fraction observed, count. Both axes 0–0.5; only bins with at least 50 observations shown, all included in metrics.

## Reference and age checks (same split, exploratory)

A constant probability fitted on **training only** (3,749/41,994) yields test Brier
0.079329 on 13,998 patients (1,216 events). Skill = 1 − model Brier / reference
Brier. The absolute gains over this simple comparator are small; this comparison
does not measure the effect of post-hoc calibration.

| Raw model | Skill | Brier minus reference [95% interval] |
|---|---:|---:|
| Logistic | 2.52% | −0.001997 [−0.002732, −0.001229] |
| Histogram boosting | 3.24% | −0.002568 [−0.003188, −0.001868] |

Age diagnostics summarize **observed minus mean predicted** readmission in
percentage points. Positive values indicate underprediction on average. These
are mean errors, not calibration curves or a test of differences between groups.

| Age (years) | Patients | Observed | Logistic gap [95% interval] | Boosting gap [95% interval] |
|---|---:|---:|---:|---:|
| 0–49 | 2,297 | 8.05% | +1.295 [+0.234, +2.416] | +0.608 [−0.465, +1.728] |
| 50–69 | 5,614 | 7.70% | −0.450 [−1.131, +0.223] | −0.435 [−1.120, +0.242] |
| 70–99 | 6,087 | 9.84% | −0.730 [−1.471, +0.008] | −0.441 [−1.185, +0.295] |

Each interval uses 1,000 paired test-patient bootstrap resamples (within band for
age checks; seed 2027), percentile limits, fixed predictors including the constant,
and no multiplicity correction. Neither training variation nor site clustering is
captured. Bands with fewer than 100 patients or fewer than 20 events or non-events
are omitted; none here. Age is also a predictor. The under-50 logistic gap deserves
independent replication, not retuning on this test set or a clinical decision.
Two CLI runs with the versions below reproduced identical JSON and SVG and left all
previous metrics unchanged.

## Re-run

Python 3.12.16; NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0. Install this repo with those versions. Keep the CSV outside Git. For optional historical replay, download the referenced script separately (SHA-256 b0d140f0caef7aff14675128830f8ab154428afd89dfcc13402e479425f8d6f9).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m readmitcal.uci_audit /path/to/diabetic_data.csv --out results/audit
# Historical script writes readmit_results.json in the current directory:
python /path/to/run.py /path/to/diabetic_data.csv
```
