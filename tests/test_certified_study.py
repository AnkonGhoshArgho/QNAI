import hashlib
import time

import pytest

from qnai.certified_study import arm_settings, completed_case, main, parse_cases, terminal_status
from qnai.crossover import canonical, make_workload, source_hashes
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import _launch, _read_checked, _save_checked
from qnli_v3.model import Records


def test_study_arms_disclose_identical_primary_and_additional_attribution_budgets():
    exact = arm_settings("adaptive-exact", 16, 8, 3)
    mixed = arm_settings("certified-learned", 16, 8, 3)
    assert exact["effective_budget"] == mixed["effective_budget"] == 16
    assert exact["steps"] == mixed["steps"] == 3
    assert exact["learned_allowed"] is False
    insertion = arm_settings("insertion", 16, 8, 3)
    control = arm_settings("exact-post-parent", 16, 8, 3)
    assert insertion["effective_budget"] == control["effective_budget"] == 8
    assert insertion["separator_budget"] == control["separator_budget"] == 1
    assert insertion["fixed_topology"] is True
    assert control["learned_allowed"] is False
    assert arm_settings("one-step", 16, 8, 3)["effective_budget"] == 16
    assert arm_settings("regression", 16, 8, 3)["fitter"] == "regression"


def test_terminal_outcome_retains_attempts_without_calling_expired_groups_complete():
    attempts = [dict(dataset="books", arm="certified-learned", status="CASE_TIMEOUT"),
                dict(dataset="books", arm="certified-learned", status="COMPLETE")]
    assert terminal_status(attempts, False) == "COMPLETE"
    assert terminal_status(attempts, True) == "TIME_BUDGET_EXHAUSTED"
    assert terminal_status(attempts[:1], False) == "COMPLETE_WITH_INCOMPLETE_CASES"


def test_result_written_before_worker_cap_failure_is_not_a_complete_comparison(tmp_path):
    result = tmp_path / "result.json"
    _save_checked(result, dict(status="COMPLETE", objective_native_gates=123))
    _save_checked(tmp_path / "worker_status.json", dict(status="RSS_LIMIT_EXCEEDED"))
    assert completed_case(result) is None
    _save_checked(tmp_path / "worker_status.json", dict(status="COMPLETE"))
    assert completed_case(result)["objective_native_gates"] == 123


@pytest.mark.parametrize("extra", [["--cases", "1000:1"], ["--cases", "1000:16", "1000:16"],
    ["--epsilon", "nan"], ["--steps", "0"], ["--max-native-gates", "-1"],
    ["--bound-analysis-limit", "-1"], ["--datasets", "books", "books"]])
def test_invalid_certified_campaign_fails_before_files_or_workers(tmp_path, extra):
    output = tmp_path / "never_created"
    with pytest.raises(SystemExit) as error:
        main(["--output", str(output), *extra])
    assert error.value.code == 2
    assert not output.exists()


def test_new_policy_runs_through_existing_guarded_worker_with_isolated_cache(tmp_path):
    records = Records((0, 1, 1, 3), key_width=2)
    path = tmp_path / "input.json"
    path.write_bytes(canonical(records.to_dict()))
    workload = make_workload(records, 8, 43)
    folder = tmp_path / "worker"
    job = dict(output=str(folder), study_output=str(tmp_path), source_hashes=source_hashes(),
        runtime=circuit_runtime(), records_file=str(path), records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        records_fingerprint=records.fingerprint, workload_fingerprint=workload["fingerprint"], dataset="unit_only",
        source={}, arm="certified-learned", search_policy="certified-learned", fitter="bucket", fanout=3,
        leaf_capacity=2, candidate_budget=4, effective_budget=4, model_fit_limit=100000,
        proposal_limit=40, bound_analysis_limit=40, lookahead=2, refinement_steps=2, steps=2,
        query_count=8, sample_seed=42, query_seed=43, epsilon=1e-6, max_qubits=10000,
        max_native_gates=0, evidence_scope="UNIT_TEST_NOT_PERFORMANCE", independent_cold_cache=True,
        circuit_cache_dir=str(folder / "cold_profile_cache"))
    result = _launch(job, time.monotonic() + 60, timeout=45, rss_gb=2)
    assert result["status"] == "COMPLETE", (folder / "worker.log").read_text()
    report = _read_checked(folder / "result.json")
    assert report["independent_cold_cache"] is True
    assert report["effective_evaluations"] <= 4
    assert report["selection"]["search"]["false_certifications"] == 0
    assert report["worker_peak_rss_bytes"] > 0
    assert set(report["operations"]) == {"point", "range"}
    for name, metrics in report["operations"].items():
        assert sum(metrics["disjoint_component_native_gates"].values()) == metrics["native_gates"]
