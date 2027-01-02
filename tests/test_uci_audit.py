import numpy as np
import pandas as pd
import pytest

from readmitcal import uci_audit as audit


def test_disposition_filter_precedes_selection():
    d = pd.DataFrame(dict(patient_nbr=[1, 1, 2, 2, 3], encounter_id=[2, 1, 4, 3, 5],
                          discharge_disposition_id=[1, 11, 1, 2, 14]))
    assert audit.cohort(d).encounter_id.tolist() == [2, 3]


def test_test_only_categories_do_not_change_train():
    d = pd.DataFrame({key: [1, 2, 3] for key in audit.NUM + audit.CAT})
    d["diag_1"] = ["123", "456", "123"]
    d["medical_specialty"] = ["a", "b", "a"]
    before = audit.design(d, [0, 1])
    d.loc[2, ["diag_1", "medical_specialty", "age"]] = ["999", "c", 1]
    after = audit.design(d, [0, 1])
    np.testing.assert_array_equal(before[:2], after[:2])


def test_paired_brier():
    y = np.array([0, 1] * 100)
    assert audit.comparison(y, y, y, draws=20) == [0, 0, 0]
    assert audit.comparison(y, y, 1 - y, draws=20) == [1, 1, 1]


def test_joint_calibration_identity():
    p = np.repeat([.25, .75], 100)
    y = np.repeat([0, 1, 0, 1], [75, 25, 25, 75])
    metrics = audit.evaluate(y, p, p)
    assert metrics["intercept"] == pytest.approx(0, abs=1e-5)
    assert metrics["slope"] == pytest.approx(1, abs=1e-5)


def test_wrong_data_fails_closed(tmp_path):
    csv = tmp_path / "input.csv"
    csv.write_text("invalid")
    with pytest.raises(ValueError, match="unmodified"):
        audit.audit(csv)


def test_reference_is_frozen_on_training_patients():
    train = np.array([0, 0, 0, 1])
    y = np.array([1, 0])
    result = audit.vs_prevalence(train, y, np.array([.75, .25]))
    assert result["train_rate"] == .25
    assert result["reference_brier"] == .3125
    assert result["delta_brier"] == [-.25, -.5, 0]
    assert result["skill"] == pytest.approx(.8)
    with pytest.raises(ValueError, match="perfect reference"):
        audit.vs_prevalence(np.zeros(4), np.zeros(2), np.ones(2))


def test_age_groups_align_predictions_and_suppress_small_cells():
    age = np.repeat(["[40-50)", "[50-60)", "[70-80)"], [100, 99, 101])
    y = np.r_[np.tile([1, 0], 50), np.tile([0, 1], 49), 0, np.zeros(101)]
    p = y.astype(float)
    p[:100] = .25
    bands = audit.age_diagnostics(age, y, p)
    assert list(bands) == ["[0,50)"]
    band = bands["[0,50)"]
    assert band["n"] == 100
    assert band["gap"][0] == .25
    assert band["gap"][1] < .25 < band["gap"][2]
    with pytest.raises(ValueError, match="age label"):
        audit.age_diagnostics(["?"], np.array([1]), np.array([.2]))
