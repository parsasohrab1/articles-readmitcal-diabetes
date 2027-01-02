"""Fixed internal audit. No row-level output, inference service or site/time claims."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import calibration as C


CSV_SHA = "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"
NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
       "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CAT = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id",
       "admission_source_id", "A1Cresult", "change", "diabetesMed", "max_glu_serum"]


def cohort(d):
    # Reproduce the historical selection rule, not an assertion about chronology.
    eligible = d[~d.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]
    return eligible.sort_values("encounter_id").drop_duplicates("patient_nbr").reset_index(drop=True)


def design(d, train):
    cats = d[CAT].astype(str)
    for name, col in [("dx1", d.diag_1.astype(str).str[:3]),
                      ("spec", d.medical_specialty.fillna("NA"))]:
        top = col.iloc[train].value_counts().index[:25]
        cats[name] = col.where(col.isin(top), "other")
    columns = pd.get_dummies(cats.iloc[train]).columns
    dummy = pd.get_dummies(cats).reindex(columns=columns, fill_value=False)
    x = pd.concat([d[NUM], dummy], axis=1).to_numpy(dtype=float)
    return (x - x[train].mean(axis=0)) / (x[train].std(axis=0) + 1e-9)


def paired_mean(delta, draws=1000):
    """Fixed-model patient bootstrap: one difference per unique test patient."""
    n = len(delta)
    rng = np.random.default_rng(2027)
    samples = [delta[rng.integers(n, size=n)].mean() for _ in range(draws)]
    return [float(delta.mean()), *np.quantile(samples, [.025, .975]).tolist()]


def comparison(y, raw, p, draws=1000):
    return paired_mean((p - y)**2 - (raw - y)**2, draws)


def vs_prevalence(train_y, y, raw):
    """Freeze the reference on training labels; score only on test patients."""
    rate = float(np.mean(train_y))
    baseline = np.full(len(y), rate)
    score = C.brier(y, baseline)
    if score == 0:
        raise ValueError("Undefined Brier skill for perfect reference")
    return dict(train_rate=rate, reference_brier=score,
                skill=1 - C.brier(y, raw) / score,
                delta_brier=comparison(y, baseline, raw))


def age_diagnostics(age, y, raw):
    """Exploratory signed gaps: positive means predictions are too low on average."""
    result = {}
    covered = 0
    for lo, hi in [(0, 50), (50, 70), (70, 100)]:
        mask = np.isin(age, [f"[{i}-{i+10})" for i in range(lo, hi, 10)])
        covered += int(mask.sum())
        obs, pred = y[mask], raw[mask]
        if len(obs) < 100 or min(obs.sum(), len(obs) - obs.sum()) < 20:
            continue
        result[f"[{lo},{hi})"] = dict(n=len(obs), observed=float(obs.mean()),
                                      predicted=float(pred.mean()),
                                      gap=paired_mean(obs - pred))
    if covered != len(y):
        raise ValueError("Unexpected age label")
    return result


def evaluate(y, raw, p):
    # Joint logistic recalibration diagnostic only: never used to adjust test scores.
    reg = LogisticRegression(C=1e12, tol=1e-9, max_iter=500).fit(C.logit(p)[:, None], y)
    return dict(auc=float(roc_auc_score(y, p)), brier=C.brier(y, p),
                delta_brier_vs_none=comparison(y, raw, p),
                intercept=float(reg.intercept_[0]), slope=float(reg.coef_[0, 0]),
                ece={str(n): C.ece(y, p, n) for n in (5, 10, 15, 20)})


def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CSV_SHA:
        raise ValueError("Expected unmodified UCI 296 diabetic_data.csv")
    d = cohort(pd.read_csv(path, na_values="?", low_memory=False))
    if len(d) != 69990 or not d.patient_nbr.is_unique or d.patient_nbr.isna().any():
        raise ValueError("Unexpected patient selection")
    y = (d.readmitted == "<30").astype(int).to_numpy()
    train, valid, test = np.split(np.random.default_rng(0).permutation(len(d)), [41994, 55992])
    x = design(d, train)
    out = {"csv_sha256": CSV_SHA, "split_seed": 0, "rows": len(d), "events": int(y.sum()),
           "split_counts": [[len(i), int(y[i].sum())] for i in (train, valid, test)]}
    for key, model in [
        ("logreg", LogisticRegression(max_iter=300, C=.1)),
        ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=.05,
                                               max_leaf_nodes=15, random_state=0)),
    ]:
        model.fit(x[train], y[train])
        pv = model.predict_proba(x[valid])[:, 1]
        pt = model.predict_proba(x[test])[:, 1]
        out[key] = dict(raw_vs_prevalence=vs_prevalence(y[train], y[test], pt),
                        raw_by_age=age_diagnostics(d.age.to_numpy()[test], y[test], pt))
        for name, method in C.METHODS.items():
            p = method().fit(pv, y[valid]).predict(pt)
            out[key][name] = evaluate(y[test], pt, p)
        # Exclude tiny cells from plotted summaries; retain all observations in metrics.
        out[key]["raw_bins"] = [row for row in C.reliability(y[test], pt, 15) if row[2] >= 50]
    return out


def plot(result):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="620" height="330">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="15" y="23">Observed vs predicted, raw models · bins with ≥50 patients</text>']
    for key, x in [("logreg", 35), ("hgb", 340)]:
        svg.append(f'<path d="M{x} 50v220h220z" stroke="#8592a3" fill="none"/>')
        for rate, observed, count in result[key]["raw_bins"]:
            svg.append(f'<circle cx="{x+440*rate:.2f}" cy="{270-440*observed:.2f}" '
                       f'r="4" fill="#075985"><title>{count} patients</title></circle>')
        for a, b, label in [(x-22, 56, ".5"), (x-12, 286, "0"), (x+215, 287, ".5"), (x+75, 310, key)]:
            svg.append(f'<text x="{a}" y="{b}">{label}</text>')
    return "\n".join(svg + ["</svg>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.csv)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "reliability.svg").write_text(plot(result), encoding="utf-8")


if __name__ == "__main__":
    main()
