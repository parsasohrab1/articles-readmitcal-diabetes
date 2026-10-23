"""Measured on the real UCI Diabetes 130-US hospitals data: 30-day readmission, calibration and subgroup audit (random 60/20/20 split by patient, 5 seeds)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from readmitcal import Calibrator, auroc, brier, design, ece, group_isotonic, load, subgroup_report

HERE = Path(__file__).parent


def run(seeds=range(5)):
    df = load(HERE / "data" / "uci" / "diabetic_data.csv")
    X_all = design(df)
    y = df["y"].values
    out = {"dataset": "UCI Diabetes 130-US hospitals 1999-2008 (first encounter per patient)", "n": int(len(df)), "readmit_30d_rate": float(y.mean()), "runs": []}
    sub_acc = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(df)); n = len(idx)
        tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
        models = {"logistic": None, "gbm": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=seed)}
        for name in models:
            if name == "logistic":
                sc = StandardScaler().fit(X_all.iloc[tr])
                clf = LogisticRegression(max_iter=500, C=0.5).fit(sc.transform(X_all.iloc[tr]), y[tr])
                prob = lambda i: clf.predict_proba(sc.transform(X_all.iloc[i]))[:, 1]
            else:
                clf = models[name].fit(X_all.iloc[tr], y[tr])
                prob = lambda i: clf.predict_proba(X_all.iloc[i])[:, 1]
            p_ca, p_te = prob(ca), prob(te)
            for cal in ("none", "platt", "isotonic"):
                c = Calibrator(cal).fit(p_ca, y[ca]); q = c.predict(p_te)
                out["runs"].append({"seed": seed, "model": name, "calibration": cal, "auroc": auroc(y[te], q), "brier": brier(y[te], q), "ece": ece(y[te], q)})
            if name == "gbm":
                for attr in ("race", "gender", "age_group"):
                    g = df[attr].values
                    iso = Calibrator("isotonic").fit(p_ca, y[ca]).predict(p_te)
                    gi = group_isotonic(p_ca, y[ca], g[ca], p_te, g[te])
                    for label, q in (("raw", p_te), ("pooled_isotonic", iso), ("group_isotonic", gi)):
                        rows = subgroup_report(y[te], q, pd.Series(g[te]))
                        sub_acc.setdefault((attr, label), []).append(max(abs(r["calibration_in_the_large"]) for r in rows))
    r = pd.DataFrame(out["runs"])
    out["summary"] = r.groupby(["model", "calibration"])[["auroc", "brier", "ece"]].mean().round(4).reset_index().to_dict("records")
    out["worst_subgroup_abs_calibration_in_the_large"] = {f"{a}/{l}": round(float(np.mean(v)), 4) for (a, l), v in sub_acc.items()}
    del out["runs"]
    return out


if __name__ == "__main__":
    r = run(); Path("results").mkdir(exist_ok=True); (HERE / "results" / "uci_readmission.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
