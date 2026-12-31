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
