# articles-readmitcal-diabetes

**ReadmitCal — calibrated 30-day readmission risk with a subgroup calibration audit.**
Research benchmark for *MIE 2027 (Medical Informatics Europe)*. Status: proof of concept, **TRL 3** (suggested 4: validated on real public data in a benchmark setting; not a validation of a deployed clinical tool). This is a **negative-result** project: the models are already well calibrated and recalibration does not help.

## What it does
- Cleans the real UCI "Diabetes 130-US hospitals 1999-2008" data (first admission per patient, deaths and hospice discharges excluded; 69,990 patients, 30-day readmission rate 9.0%).
- Builds features (numeric, categorical, ICD-9 diagnosis groups), trains logistic regression and gradient boosting (60/20/20 split by patient).
- Calibrates with Platt scaling and isotonic regression; reports AUROC, Brier score and expected calibration error (ECE) overall and per subgroup (race, gender, age group).
- Group-conditional isotonic recalibration with fallback to the pooled map for small groups; bootstrap 95% confidence intervals for each subgroup's calibration gap.

## Measured results (real data; 5 random splits)
| Model | AUROC | ECE (no calibration / Platt / isotonic) |
|---|---|---|
| logistic regression | 0.645 | 0.0068 / 0.0071 / 0.0074 |
| gradient boosting | 0.647 | 0.0066 / 0.0069 / 0.0064 |
| gradient boosting + ICD-9 groups | 0.652 | 0.0069 |

- **Both models are already well calibrated; recalibration (pooled or group-conditional) does not reduce subgroup gaps.**
- Bootstrap CIs (seed-0 split): every subgroup's calibration-in-the-large interval includes zero (e.g. African American [-0.010, 0.013], Hispanic [-0.033, 0.019], female [-0.012, 0.0002]). The earlier-looking largest gap (0.027) was sampling noise in small groups.
- The limiting factor is **discrimination (AUROC ≈ 0.65)**, consistent with published results on this dataset.

## Limitations
One hospital-network dataset from 1999-2008; first admissions only; no temporal split; no social determinants; subgroup CIs from a single split. Novelty is low and patentability very low; the contribution is a transparent, reproducible audit.

## Run
```
pip install -r requirements.txt
python -m pytest tests -q
python run_uci.py      # calibration and subgroup audit
python run_v2.py       # ICD-9 features and bootstrap CIs
```
Download the UCI "Diabetes 130-US hospitals" zip (archive.ics.uci.edu/dataset/296, CC BY 4.0) and unzip it into `data/uci/` (not committed).

## Data policy
Only real UCI encounters produce reported numbers. Synthetic data appear only in unit tests with known behaviour and are labelled as such.

## More
`DEVELOPMENT.md` (status per requirement), `docs/RESULTS_AND_PRIOR_ART.md` (results, prior art, patentability notes).
