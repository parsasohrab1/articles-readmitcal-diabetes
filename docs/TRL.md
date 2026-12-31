# TRL assessment – ReadmitCal

Level reached: **TRL 4 – component/subsystem validated in the laboratory.**

| Evidence | Status |
|----------|--------|
| Basic principle formulated (calibration ≠ discrimination; subgroup miscalibration) | done (README) |
| Working prototype with defined interfaces (package, CLI, loader) | done |
| Automated tests of metrics, recalibrators, split leakage, loader schema, CLI | `pytest`, run in CI |
| Validation against a known ground truth | synthetic cohort with a planted subgroup shift; temperature recovery test |
| Reproducible end-to-end run | `readmitcal run` |

[UCI internal retrospective audit](uci/README.md) completed. Remaining gaps: independent hospital validation, clinical review of subgroup definitions, privacy review and validation in a relevant environment.
