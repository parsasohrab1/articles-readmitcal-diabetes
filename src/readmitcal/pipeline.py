"""End-to-end experiment: train, calibrate, evaluate overall and by subgroup."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from . import calibration as C
from .synthetic import FEATURES

MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "gbm": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0),
}


def split_by_patient(d, seed=0):
    """60/20/20 train/calibration/test, never splitting one patient across parts."""
    g = d["patient_id"].values
    a = GroupShuffleSplit(1, test_size=0.4, random_state=seed)
    tr, rest = next(a.split(d, groups=g))
    b = GroupShuffleSplit(1, test_size=0.5, random_state=seed)
    ca, te = next(b.split(d.iloc[rest], groups=g[rest]))
    return d.iloc[tr], d.iloc[rest[ca]], d.iloc[rest[te]]


def run(d, group_col="insurance", seed=0, thresholds=(0.1, 0.2, 0.3)):
    tr, ca, te = split_by_patient(d, seed)
    rows, groups = [], {}
    for mname, mk in MODELS.items():
        m = mk().fit(tr[FEATURES], tr["readmit30"])
        pc, pt = m.predict_proba(ca[FEATURES])[:, 1], m.predict_proba(te[FEATURES])[:, 1]
        variants = {k: C.METHODS[k]().fit(pc, ca["readmit30"]).predict(pt) for k in C.METHODS}
        for k in ("platt", "isotonic", "temperature"):
            gr = C.GroupRecalibrator(k).fit(pc, ca["readmit30"], ca[group_col].values)
            variants[f"group_{k}"] = gr.predict(pt, te[group_col].values)
        y = te["readmit30"].values
        for vname, p in variants.items():
            gmax = max((v["ece"] for v in C.group_report(y, p, te[group_col].values).values()), default=float("nan"))
            rows.append({"model": mname, "recalibration": vname, "auc": roc_auc_score(y, p), "brier": C.brier(y, p), "ece": C.ece(y, p),
                         "worst_group_ece": gmax, **{f"net_benefit@{t}": C.net_benefit(y, p, t) for t in thresholds}})
            groups[f"{mname}/{vname}"] = C.group_report(y, p, te[group_col].values)
    return pd.DataFrame(rows), groups
