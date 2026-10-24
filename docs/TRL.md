# TRL assessment – ReadmitCal

Level reached: **TRL 4 – component/subsystem validated in the laboratory.**

| Evidence | Status |
|----------|--------|
| Basic principle formulated (calibration ≠ discrimination; subgroup miscalibration) | done (README) |
| Working prototype with defined interfaces (package, CLI, loader) | done |
| Automated tests of metrics, recalibrators, split leakage, loader schema, CLI | `pytest` – 8 tests, run in CI |
| Validation against a known ground truth | synthetic cohort with a planted subgroup shift; temperature recovery test |
| Reproducible end-to-end run | `readmitcal run` |

Gaps before TRL 5: run on the real UCI cohort and one hospital data set, external validation, clinical review of subgroup definitions, and a data-protection review.
