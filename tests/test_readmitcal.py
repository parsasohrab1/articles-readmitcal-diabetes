import numpy as np
import pandas as pd

from readmitcal import Calibrator, design, ece, group_isotonic, load, subgroup_report


def test_ece_zero_for_perfectly_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert ece(y, p) < 0.02
    assert ece(y, np.clip(p * 0.2, 0, 1)) > 0.2


def test_calibrators_reduce_ece_on_miscalibrated_scores():
    rng = np.random.default_rng(1)
    true_p = rng.random(30000) * 0.4
    y = (rng.random(30000) < true_p).astype(int)
    score = np.clip(true_p * 2.2, 0, 1)                           # systematically over-predicting
    cal, te = slice(0, 15000), slice(15000, 30000)
    raw = ece(y[te], score[te])
    for kind in ("platt", "isotonic"):
        q = Calibrator(kind).fit(score[cal], y[cal]).predict(score[te])
        assert ece(y[te], q) < raw / 3


def test_group_isotonic_fixes_group_specific_bias_and_subgroup_report():
    rng = np.random.default_rng(2)
    n = 40000
    g = rng.choice(["A", "B"], n)
    base = rng.random(n) * 0.3
    y = (rng.random(n) < np.where(g == "A", base, base * 1.8)).astype(int)         # group B truly riskier than the score says
    score = base
    cal, te = np.arange(n) < n // 2, np.arange(n) >= n // 2
    pooled = Calibrator("isotonic").fit(score[cal], y[cal]).predict(score[te])
    grouped = group_isotonic(score[cal], y[cal], g[cal], score[te], g[te])
    worst = lambda q: max(abs(r["calibration_in_the_large"]) for r in subgroup_report(y[te], q, pd.Series(g[te])))
    assert worst(grouped) < worst(pooled) / 2


import os
import pytest


@pytest.mark.skipif(not os.path.exists("data/uci/diabetic_data.csv"), reason="download the UCI Diabetes 130 zip and unzip into data/uci/")
def test_real_data_loads_and_cleans():
    df = load("data/uci/diabetic_data.csv")
    assert df["patient_nbr"].is_unique and 0.05 < df["y"].mean() < 0.15 and len(df) > 60000
    X = design(df)
    assert len(X) == len(df) and X.notna().all().all()
