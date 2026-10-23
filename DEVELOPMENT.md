# ReadmitCal — development status (branch `develop`, 2026-10-23)

| Requirement | Status |
|---|---|
| FR-01 load CSV and clean (first admission per patient, drop deaths/hospice) | done (`readmitcal.load`) |
| FR-02 numeric/categorical features and ICD-9 diagnosis groups | done (`design`; ICD groups in `run_v2.py`) |
| FR-03 logistic regression and gradient boosting, 60/20/20 split by patient | done (`run_uci.py`) |
| FR-04 Platt and isotonic calibration on a calibration split | done (`Calibrator`) |
| FR-05 AUROC, Brier, ECE overall and per subgroup | done (`ece`, `brier`, `auroc`, `subgroup_report`) |
| FR-06 bootstrap 95% CIs for subgroup calibration gaps | done in `run_v2.py` (seed-0 split only) |
| FR-07 group-conditional isotonic recalibration with pooled fallback | done (`group_isotonic`) |
| Performance: 5 splits in about 2 minutes on CPU | met (measured) |

Tests: `python -m pytest tests -q` (3 pass; the real-data test is skipped when `data/uci/diabetic_data.csv` is absent). Results: `results/uci_readmission.json`, `results/icd_and_ci.json`.

## Not done / open
- Temporal validation, other hospital systems, confidence intervals across several splits, comparison with published fairness audits.
- Prior-art search is partial (web search restricted to patent sites); attorney check pending (health-informatics applications 3422/3425).

## Synthetic data policy
No synthetic data in any reported result. Synthetic scores appear only in unit tests (known behaviour).
