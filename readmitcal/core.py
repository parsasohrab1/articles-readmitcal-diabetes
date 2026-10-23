"""ReadmitCal: calibrated 30-day readmission risk with subgroup calibration audit (UCI 'Diabetes 130-US hospitals', real EHR-derived encounters).

Steps: load -> clean (first encounter per patient, drop deaths/hospice discharges) -> features -> model -> calibration (Platt / isotonic) -> metrics
(AUROC, Brier, ECE) overall and per subgroup (race, gender, age) -> optional group-conditional isotonic recalibration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
CAT = ["admission_type_id", "discharge_disposition_id", "admission_source_id", "insulin", "change", "diabetesMed", "A1Cresult", "max_glu_serum"]
DEAD_OR_HOSPICE = {11, 13, 14, 19, 20, 21}                      # discharged expired / to hospice (IDS_mapping.csv)
AGE_ORDER = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["?"])
    df = df[~df["discharge_disposition_id"].isin(DEAD_OR_HOSPICE)]
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")      # one index admission per patient avoids patient leakage
    df["y"] = (df["readmitted"] == "<30").astype(int)
    df["age_mid"] = df["age"].map({a: 5 + 10 * i for i, a in enumerate(AGE_ORDER)})
    df["age_group"] = pd.cut(df["age_mid"], [0, 40, 60, 75, 101], labels=["<40", "40-59", "60-74", "75+"], right=False).astype(str)
    df["race"] = df["race"].fillna("Unknown")
    return df.reset_index(drop=True)


def design(df: pd.DataFrame, cols_cat: Iterable[str] = CAT, ref: pd.DataFrame = None) -> pd.DataFrame:
    X = df[NUM + ["age_mid"]].astype(float).copy()
    cat = pd.get_dummies(df[list(cols_cat)].astype(str), dtype=float)
    X = pd.concat([X, cat], axis=1)
    if ref is not None:
        X = X.reindex(columns=ref.columns, fill_value=0.0)
    return X


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-frequency bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < bins * 2:
        bins = max(2, len(y) // 2)
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    return float(sum(len(c) / len(y) * abs(y[c].mean() - p[c].mean()) for c in chunks if len(c)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def auroc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


class Calibrator:
    """Platt (logistic on the logit) or isotonic mapping fitted on a calibration split."""

    def __init__(self, kind: str = "isotonic"):
        self.kind = kind

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.kind == "isotonic":
            self.m_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        elif self.kind == "platt":
            z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            self.m_ = LogisticRegression(C=1e6).fit(z.reshape(-1, 1), y)
        elif self.kind == "none":
            self.m_ = None
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        if self.kind == "none":
            return np.asarray(p)
        if self.kind == "isotonic":
            return self.m_.predict(p)
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        return self.m_.predict_proba(z.reshape(-1, 1))[:, 1]


def group_isotonic(p_cal, y_cal, g_cal, p_test, g_test, min_n: int = 200) -> np.ndarray:
    """Group-conditional isotonic recalibration; groups with fewer than `min_n` calibration points fall back to the pooled isotonic map."""
    pooled = Calibrator("isotonic").fit(p_cal, y_cal)
    out = pooled.predict(p_test).copy()
    for g in np.unique(g_test):
        m = g_cal == g
        if m.sum() >= min_n and 0 < y_cal[m].sum() < m.sum():
            out[g_test == g] = Calibrator("isotonic").fit(p_cal[m], y_cal[m]).predict(p_test[g_test == g])
    return out


def subgroup_report(y, p, groups: pd.Series, min_n: int = 200) -> List[Dict]:
    rows = []
    for g, idx in groups.groupby(groups).groups.items():
        i = np.array([groups.index.get_loc(k) for k in idx])
        if len(i) < min_n:
            continue
        rows.append({"group": str(g), "n": int(len(i)), "event_rate": float(np.mean(y[i])), "mean_pred": float(np.mean(p[i])),
                     "calibration_in_the_large": float(np.mean(y[i]) - np.mean(p[i])), "ece": ece(y[i], p[i]), "auroc": auroc(y[i], p[i])})
    return rows
