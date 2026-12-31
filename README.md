# ReadmitCal – calibration of 30-day readmission risk models (diabetes)

Reproducible benchmark that checks whether a readmission risk model gives **trustworthy probabilities**, not only a good ranking,
overall and within subgroups (insurance, age group), and compares post-hoc recalibration methods.

**Maturity: TRL 4** (component validated in the laboratory, on a synthetic cohort with a known ground truth). See [docs/TRL.md](docs/TRL.md).
The [official UCI replay and fixed-split audit](docs/uci/README.md) are internal retrospective evidence, not external clinical validation. The generic CLI below uses a different, encounter-level protocol.

## What it does (SRS summary)
| ID | Requirement | Where |
|----|-------------|-------|
| FR-01 | Load a cohort: synthetic generator or UCI `diabetic_data.csv` | `synthetic.py` |
| FR-02 | Patient-level 60/20/20 split (train / calibration / test), no patient in two parts | `pipeline.split_by_patient` |
| FR-03 | Models: logistic regression, gradient boosting | `pipeline.MODELS` |
| FR-04 | Metrics: AUC, Brier, ECE, reliability curve, decision-curve net benefit | `calibration.py` |
| FR-05 | Recalibration: Platt, isotonic, temperature scaling, and the same **within subgroups** | `calibration.py` |
| FR-06 | Subgroup report: n, ECE, observed/expected ratio; worst-group ECE | `calibration.group_report` |
| FR-07 | CLI producing `summary.csv` and `groups.json` | `cli.py` |

## Run
```bash
pip install -e ".[dev]"
pytest -q
readmitcal run --n 20000 --out results                 # synthetic cohort
readmitcal run --data diabetic_data.csv --out results  # real UCI data
```

## Lab result on the synthetic cohort (n = 20 000, seed 0; not a clinical claim)
Overall ECE is already small for the logistic model (0.007), but the uninsured subgroup is badly miscalibrated
(ECE 0.107, observed/expected 1.56). Subgroup-wise recalibration lowers the worst-group ECE to 0.038–0.062 depending on the method,
while AUC is unchanged or slightly better. Numbers vary with seed; run the command above to reproduce.

## Article
`article/abstract.md` holds the abstract draft for the target venue. Replace the bracketed placeholders only with values measured on real data.
