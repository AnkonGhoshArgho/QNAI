from copy import deepcopy

import pytest

from qnai.provable_study import _save_checked
from scripts.analyze_certified_study import check_prediction, export


def fixture():
    actual = {"point": dict(native_gates=10, logical_gates=4, t_count=2, peak_qubits=8,
        peak_live_qubits=6, native_operations={"x": 8, "t": 2})}
    bounds = {"point": {key: dict(lower=value, upper=value) for key, value in actual["point"].items()
                        if key != "native_operations"}}
    bounds["point"]["native_operations"] = actual["point"]["native_operations"]
    return dict(objective=dict(lower=10, upper=10), operations=bounds), actual


def test_export_checks_all_gate_and_logical_width_metrics():
    prediction, actual = fixture()
    assert check_prediction(prediction, actual)
    for field in ("native_gates", "logical_gates", "t_count", "peak_qubits", "peak_live_qubits"):
        changed = deepcopy(actual)
        changed["point"][field] += 1
        with pytest.raises(AssertionError, match="interval"):
            check_prediction(prediction, changed)
    changed = deepcopy(actual)
    changed["point"]["native_operations"] = {"x": 7, "t": 3}
    with pytest.raises(AssertionError, match="histogram"):
        check_prediction(prediction, changed)


def test_unknown_is_unchecked_and_missing_finite_operation_is_rejected():
    prediction, actual = fixture()
    assert check_prediction(dict(prediction, objective=dict(lower=0, upper=None)), actual) is False
    with pytest.raises(AssertionError, match="operation set"):
        check_prediction(dict(prediction, operations={}), actual)


def test_running_or_failed_study_is_not_exported_as_completed_evidence(tmp_path):
    for status in ("RUNNING", "FAILED"):
        study = tmp_path / status
        study.mkdir()
        _save_checked(study / "manifest.json", dict(identity={}))
        _save_checked(study / "runtime.json", dict(status=status))
        with pytest.raises(ValueError, match="completed or explicitly deadlined"):
            export(study, tmp_path / "output")
    assert not (tmp_path / "output").exists()
