"""Synthetic diabetes-admission cohort with a known risk function.

The generator is for lab validation only. Subgroup miscalibration is built in on purpose
(the true risk of the 'high_risk_group' is shifted), so a calibration method can be
checked against a ground truth that real data does not offer.
"""
import numpy as np
import pandas as pd

FEATURES = ["age", "time_in_hospital", "n_medications", "n_prior_inpatient", "n_diagnoses", "a1c_high", "insulin", "emergency_admission"]
GROUPS = ["age_group", "insurance"]


def generate(n=20000, seed=42, group_shift=0.6):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(62, 15, n), 18, 95)
    insurance = rng.choice(["public", "private", "none"], n, p=[0.55, 0.38, 0.07])
    d = pd.DataFrame({
        "patient_id": rng.integers(0, n // 2, n),
        "age": age,
        "time_in_hospital": np.clip(rng.poisson(4, n) + 1, 1, 14),
        "n_medications": np.clip(rng.poisson(14, n), 1, 40),
        "n_prior_inpatient": rng.poisson(0.6, n),
        "n_diagnoses": np.clip(rng.poisson(7, n), 1, 16),
        "a1c_high": rng.binomial(1, 0.35, n),
        "insulin": rng.binomial(1, 0.5, n),
        "emergency_admission": rng.binomial(1, 0.45, n),
        "insurance": insurance,
    })
    d["age_group"] = pd.cut(d["age"], [0, 45, 65, 80, 120], labels=["<45", "45-64", "65-79", "80+"]).astype(str)
    z = (-3.1 + 0.015 * (d.age - 60) + 0.07 * d.time_in_hospital + 0.02 * d.n_medications + 0.35 * d.n_prior_inpatient
         + 0.05 * d.n_diagnoses + 0.30 * d.a1c_high + 0.15 * d.insulin + 0.20 * d.emergency_admission)
    # group-specific shift the model cannot see directly -> subgroup miscalibration
    z = z + group_shift * (d.insurance == "none") - 0.3 * group_shift * (d.age_group == "<45")
    d["true_risk"] = 1 / (1 + np.exp(-z))
    d["readmit30"] = rng.binomial(1, d["true_risk"])
    return d


def load_uci_diabetes(path):
    """Load UCI 'Diabetes 130-US hospitals' diabetic_data.csv into the same schema as generate()."""
    r = pd.read_csv(path, na_values="?")
    age_mid = {f"[{a}-{a+10})": a + 5 for a in range(0, 100, 10)}
    d = pd.DataFrame({
        "patient_id": r["patient_nbr"],
        "age": r["age"].map(age_mid),
        "time_in_hospital": r["time_in_hospital"],
        "n_medications": r["num_medications"],
        "n_prior_inpatient": r["number_inpatient"],
        "n_diagnoses": r["number_diagnoses"],
        "a1c_high": r["A1Cresult"].isin([">7", ">8"]).astype(int),
        "insulin": (r["insulin"] != "No").astype(int),
        "emergency_admission": (r["admission_type_id"] == 1).astype(int),
        "insurance": r["payer_code"].map(lambda p: "none" if p == "SP" or pd.isna(p) else ("public" if p in ("MC", "MD") else "private")),
        "readmit30": (r["readmitted"] == "<30").astype(int),
    })
    d["age_group"] = pd.cut(d["age"], [0, 45, 65, 80, 120], labels=["<45", "45-64", "65-79", "80+"]).astype(str)
    return d.dropna(subset=["age"]).reset_index(drop=True)
