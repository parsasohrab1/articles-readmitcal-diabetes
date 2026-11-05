# Business Requirements Specification (BRS)

**Product:** ReadmitCal (articles-readmitcal-diabetes)
*Reconstructed from the README, the requirements document, the TRL assessment and the tests of this repository. Not reviewed by the owner. A patent attorney must review before publication of method details.*

## 1. Business problem
A 30-day readmission model is usually judged by how well it ranks patients. Hospitals act on the probabilities, and those can be wrong overall or in subgroups (insurance, age group) even when the ranking is good.

## 2. Business objectives
| ID | Objective |
|----|-----------|
| BO-1 | Check calibration, not only discrimination, overall and per subgroup |
| BO-2 | Compare recalibration methods (Platt, isotonic, temperature) and their per-subgroup versions |
| BO-3 | Report the worst-group calibration error |
| BO-4 | Make the check reproducible end to end |

## 3. Users and stakeholders (proposed; to be confirmed by the owner)
Hospital quality and analytics teams; clinical-informatics researchers.

## 4. Scope
In scope: benchmark on a synthetic cohort with a planted subgroup shift; a loader for the UCI Diabetes 130-US hospitals file (schema-tested).
Out of scope: real-data validation, deployment in a hospital workflow, clinical decision rules.

## 5. Constraints and assumptions
- All data are synthetic or public benchmark data; the product makes no clinical, operational or regulatory claim.
- Maturity is TRL 4 (see docs/TRL.md).

## 6. Success measures (to be measured on real data)
Expected calibration error overall and for the worst group before and after recalibration on the UCI cohort; net benefit at a chosen threshold; stability across seeds.
