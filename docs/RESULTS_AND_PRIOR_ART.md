# ReadmitCal — measured results, prior art, patentability (preliminary, NOT legal advice)
## Measured (run_uci.py -> results/uci_readmission.json; 5 random 60/20/20 splits; 30-day readmission rate 8.98% of 69,990 patients)
| Model | Calibration | AUROC | Brier | ECE |
|---|---|---|---|---|
| logistic | none / Platt / isotonic | 0.645 / 0.645 / 0.644 | 0.0778 / 0.0778 / 0.0779 | 0.0068 / 0.0071 / 0.0074 |
| gradient boosting | none / Platt / isotonic | 0.647 / 0.647 / 0.646 | 0.0774 / 0.0774 / 0.0776 | 0.0066 / 0.0069 / 0.0064 |
Worst subgroup |calibration-in-the-large| (groups with >= 200 test patients): race raw 0.027, pooled isotonic 0.028, group isotonic 0.024; gender 0.005 / 0.007 / 0.006; age group 0.007 / 0.008 / 0.013.
**Reading (negative result): both models are already well calibrated out of the box (ECE < 0.01), recalibration changes nothing, and group-conditional isotonic recalibration does not reduce subgroup gaps (it worsens the age groups). The largest gap (0.027) is for small race groups where sampling noise is large; no confidence intervals or significance tests were computed. Discrimination is weak (AUROC 0.645), consistent with published results on this dataset (e.g. logistic 0.64, XGBoost 0.67).**
Limitations: single hospital-network dataset 1999-2008, first encounters only, no temporal split, no social variables, subgroup gaps without CIs — **[to be measured]**.
## Improvement round 2 (run_v2.py -> results/icd_and_ci.json)
- ICD-9 diagnosis-group features (Strack et al. grouping of diag_1..3): gradient-boosting AUROC 0.647 -> 0.652 (small gain); ECE stays 0.007.
- Bootstrap 95% CIs (500 resamples, seed-0 test split) for calibration-in-the-large: **every subgroup's interval includes zero** (race: African American [-0.010, 0.013], Caucasian [-0.007, 0.003], Hispanic [-0.033, 0.019], Other [-0.044, 0.018], Unknown [-0.039, 0.007]; gender: female [-0.012, 0.0002], male [-0.005, 0.008]; age groups all within +-0.017). The earlier 'worst gap 0.027' was sampling noise in small groups.
**Conclusion strengthened: no statistically detectable subgroup calibration gap and no benefit from recalibration on this dataset; the limiting factor is discrimination (AUROC ~0.65).** Still one dataset and one split for the CIs.
## Prior art (web search; partial)
- AUROC 0.64-0.67 on this dataset is already published (Cureus 2025, GitHub projects; PMC12085305). Nothing found that reports calibration by race on it, so a subgroup calibration audit is incremental but not previously reported (as far as found).
- Patents: readmission risk models with regression (US8751257B2, US20140136227A1 abandoned), predicting/preventing readmissions (US10943676B2). No patent found on group-conditional recalibration for readmission models. Patentability: very low.
## Must not be disclosed
Nothing from the 37 applications is used. Check with the attorney that no health-informatics application (e.g. diagnostics/big-data analysis, 3422/3425) covers calibration or fairness auditing.
