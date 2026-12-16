import json

import pytest

from qnli_v3.model import Records
from qnli_v3.planner import CandidateSpec, evaluate_candidate, plan


def test_finite_planner_includes_same_baseline_and_selects_actual_counts(tmp_path):
    records = Records([0, 1], key_width=1, payload_width=0)
    specs = [CandidateSpec(leaf_capacity=2, precisions=(0,), learned=learned)
             for learned in (False, True)]
    report = plan(records, specs, tmp_path, range_calls=0, point_calls=1, max_qubits=200)
    feasible = [row for row in report["evaluated"] if row["status"].startswith("CERTIFIED_FEASIBLE")]
    assert len(feasible) == 2
    selected = next(row for row in feasible if row["candidate_id"] == report["selected_candidate"])
    assert selected["objective_native_gates"] == min(row["objective_native_gates"] for row in feasible)
    assert json.loads((tmp_path / "plan.json").read_text())["selected_candidate"] == report["selected_candidate"]


def test_rejects_caps_and_never_claims_global_infeasibility(tmp_path):
    records = Records([0, 1], key_width=1)
    report = plan(records, [CandidateSpec(learned=False)], tmp_path, max_qubits=1, range_calls=0)
    assert report["status"] == "NO_CERTIFIED_FEASIBLE_CANDIDATE"
    assert report["selected_candidate"] is None
    assert report["evaluated"][0]["status"] == "REJECTED"


def test_candidate_limit_and_invalid_workload(tmp_path):
    records = Records([], key_width=1)
    specs = [CandidateSpec(learned=True), CandidateSpec(learned=False)]
    report = plan(records, specs, tmp_path, candidate_limit=1, range_calls=0)
    assert len(report["evaluated"]) == 1
    assert report["omitted_by_candidate_limit"] == 1
    assert not report["evaluated"][0]["spec"]["learned"]
    with pytest.raises(ValueError):
        evaluate_candidate(records, specs[0], tmp_path, point_calls=0, range_calls=0)
    with pytest.raises(ValueError):
        plan(records, [specs[0]], tmp_path)


def test_range_full_error_is_bounded_after_native_compilation(tmp_path):
    result = evaluate_candidate(Records([0, 1, 1], key_width=1), CandidateSpec(learned=False),
                                tmp_path, epsilon=0.1, point_calls=0, range_calls=1)
    assert result["status"].startswith("CERTIFIED_FEASIBLE")
    assert result["operations"]["range"]["end_to_end_state_error_bound"] <= 0.1
    assert result["operations"]["range"]["throughput_status"] == "NOT_MEASURED"
