# Software Requirements Specification (SRS)

**Product:** ReadmitCal
*Reconstructed from the README, the requirements document, the TRL assessment and the tests of this repository. Not reviewed by the owner. A patent attorney must review before publication of method details.*

Requirements as listed in the README; test evidence is by function name in `tests/test_readmitcal.py` (8 tests).

| ID | Requirement | Module | Test evidence |
|----|-------------|--------|---------------|
| FR-01 | Load a cohort: synthetic generator or UCI `diabetic_data.csv` | `synthetic.py` | `test_uci_loader_schema` |
| FR-02 | Patient-level 60/20/20 split, no patient in two parts | `pipeline.split_by_patient` | `test_split_never_shares_patients` |
| FR-03 | Models: logistic regression, gradient boosting | `pipeline.MODELS` | exercised by `test_cli_writes_outputs` |
| FR-04 | Metrics: AUC, Brier, ECE, reliability curve, net benefit | `calibration.py` | `test_ece_zero_for_perfect_and_large_for_biased`, `test_brier_and_netbenefit_basic` |
| FR-05 | Recalibration: Platt, isotonic, temperature, and the same within subgroups | `calibration.py` | `test_recalibrators_fix_overconfident_scores`, `test_temperature_recovers_scale`, `test_group_recalibration_reduces_worst_group_ece` |
| FR-06 | Subgroup report: n, ECE, observed/expected ratio, worst-group ECE | `calibration.group_report` | `test_group_recalibration_reduces_worst_group_ece` |
| FR-07 | CLI writing `summary.csv` and `groups.json` | `cli.py` | `test_cli_writes_outputs` |

