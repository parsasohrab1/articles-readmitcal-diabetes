"""Improvement round: ICD-9 diagnosis-group features (Strack et al. 2014 grouping) and bootstrap confidence intervals for subgroup calibration gaps (real UCI data)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from readmitcal import Calibrator, auroc, brier, design, ece, load

HERE = Path(__file__).parent


def icd_group(code):
    if pd.isna(code): return "none"
    c = str(code)
    if c.startswith(("V", "E")): return "other"
    try: v = float(c)
    except ValueError: return "other"
    if 250 <= v < 251: return "diabetes"
    if 390 <= v <= 459 or v == 785: return "circulatory"
    if 460 <= v <= 519 or v == 786: return "respiratory"
    if 520 <= v <= 579 or v == 787: return "digestive"
    if 800 <= v <= 999: return "injury"
    if 710 <= v <= 739: return "musculoskeletal"
    if 580 <= v <= 629 or v == 788: return "genitourinary"
    if 140 <= v <= 239: return "neoplasms"
    return "other"


def boot_gap(y, p, idx, n=500, seed=0):
    rng = np.random.default_rng(seed); gaps = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True); gaps.append(y[b].mean() - p[b].mean())
    return float(np.mean(gaps)), float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))


def run(seeds=range(5)):
    df = load(HERE / "data" / "uci" / "diabetic_data.csv")
    for k in ("diag_1", "diag_2", "diag_3"): df[k + "_grp"] = df[k].map(icd_group)
    y = df["y"].values
    X0 = design(df)
    X1 = pd.concat([X0, pd.get_dummies(df[["diag_1_grp", "diag_2_grp", "diag_3_grp"]], dtype=float)], axis=1)
    res = {"auroc_base": [], "auroc_icd": [], "ece_icd": []}; gaps = {}
    for seed in seeds:
        rng = np.random.default_rng(seed); idx = rng.permutation(len(df)); n = len(idx)
        tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
        for name, X in (("base", X0), ("icd", X1)):
            m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=seed).fit(X.iloc[tr], y[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            res["auroc_" + name].append(auroc(y[te], p))
            if name == "icd":
                res["ece_icd"].append(ece(y[te], p))
                if seed == 0:
                    for attr in ("race", "gender", "age_group"):
                        g = df[attr].values[te]
                        for lab in np.unique(g):
                            ii = np.where(g == lab)[0]
                            if len(ii) >= 200: gaps[f"{attr}={lab}"] = {"n": int(len(ii)), "gap_mean_ci95": [round(v, 4) for v in boot_gap(y[te], p, ii)]}
    return {"auroc_base_gbm": float(np.mean(res["auroc_base"])), "auroc_with_icd_groups": float(np.mean(res["auroc_icd"])), "ece_with_icd_groups": float(np.mean(res["ece_icd"])), "subgroup_calibration_gap_bootstrap_seed0": gaps}


if __name__ == "__main__":
    r = run(); (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / "icd_and_ci.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
