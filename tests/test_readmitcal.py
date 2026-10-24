import numpy as np
import pandas as pd

from readmitcal import calibration as C, pipeline, synthetic, cli


def test_ece_zero_for_perfect_and_large_for_biased():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 50000)
    y = rng.binomial(1, p)
    assert C.ece(y, p) < 0.02
    assert C.ece(y, np.clip(p * 0.5, 0, 1)) > 0.1


def test_brier_and_netbenefit_basic():
    y = np.array([0, 1, 1, 0])
    assert C.brier(y, y) == 0
    assert C.net_benefit(y, np.array([0.1, 0.9, 0.9, 0.1]), 0.5) == 0.5


def test_recalibrators_fix_overconfident_scores():
    rng = np.random.default_rng(1)
    true = rng.uniform(0.02, 0.6, 20000)
    y = rng.binomial(1, true)
    over = C.sigmoid(C.logit(true) * 2.0)           # overconfident
    for k in ("platt", "isotonic", "temperature"):
        cal = C.METHODS[k]().fit(over[:10000], y[:10000])
        assert C.ece(y[10000:], cal.predict(over[10000:])) < C.ece(y[10000:], over[10000:]) / 2, k


def test_temperature_recovers_scale():
    rng = np.random.default_rng(2)
    z = rng.normal(-1, 1.5, 40000)
    y = rng.binomial(1, C.sigmoid(z))
    t = C.Temperature().fit(C.sigmoid(z * 2.0), y).t
    assert 1.8 < t < 2.2


def test_split_never_shares_patients():
    d = synthetic.generate(4000)
    tr, ca, te = pipeline.split_by_patient(d)
    s = [set(x.patient_id) for x in (tr, ca, te)]
    assert not (s[0] & s[1]) and not (s[0] & s[2]) and not (s[1] & s[2])


def test_group_recalibration_reduces_worst_group_ece():
    d = synthetic.generate(30000, group_shift=0.9)
    table, _ = pipeline.run(d, "insurance")
    t = table[table.model == "logistic"].set_index("recalibration")
    assert t.loc["group_platt", "worst_group_ece"] < t.loc["none", "worst_group_ece"]
    assert t.loc["platt", "ece"] <= t.loc["none", "ece"] + 0.01


def test_uci_loader_schema(tmp_path):
    f = tmp_path / "d.csv"
    pd.DataFrame({"patient_nbr": [1, 2], "age": ["[60-70)", "[70-80)"], "time_in_hospital": [3, 5], "num_medications": [10, 20],
                  "number_inpatient": [0, 2], "number_diagnoses": [5, 9], "A1Cresult": [">8", "None"], "insulin": ["Up", "No"],
                  "admission_type_id": [1, 3], "payer_code": ["MC", "?"], "readmitted": ["<30", "NO"]}).to_csv(f, index=False)
    d = synthetic.load_uci_diabetes(f)
    assert list(d.readmit30) == [1, 0] and set(synthetic.FEATURES) <= set(d.columns) and d.insurance.tolist() == ["public", "none"]


def test_cli_writes_outputs(tmp_path):
    cli.main(["run", "--n", "3000", "--out", str(tmp_path)])
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "groups.json").exists()
