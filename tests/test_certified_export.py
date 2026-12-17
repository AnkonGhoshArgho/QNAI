from copy import deepcopy
import gzip
import hashlib
import json
import time

import pytest

from qnai.crossover import canonical, make_workload, source_hashes
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import _launch, _read_checked, _save_checked
from qnli_v3.model import Records
from scripts.analyze_certified_study import check_prediction, effective_fitter, export, register_stage, worker_attempts
from scripts.analyze_provable_study import restore_rows


def fixture():
    actual = {"point": dict(native_gates=10, logical_gates=4, t_count=2, peak_qubits=8,
        peak_live_qubits=6, native_operations={"x": 8, "t": 2})}
    bounds = {"point": {key: dict(lower=value, upper=value) for key, value in actual["point"].items()
                        if key != "native_operations"}}
    bounds["point"]["native_operations"] = actual["point"]["native_operations"]
    return dict(objective=dict(lower=10, upper=10), operations=bounds), actual


def test_export_distinguishes_ignored_generic_worker_fitter_from_executed_policy():
    for arm in ("separator", "adaptive-exact", "exact-post-parent"):
        assert effective_fitter(dict(arm=arm, fitter="bucket")) == "none"
    for arm in ("diverse", "provable"):
        assert effective_fitter(dict(arm=arm, fitter="bucket")) == "regression"
    assert effective_fitter(dict(arm="certified-learned", fitter="bucket")) == "bucket"
    assert effective_fitter(dict(arm="regression", fitter="regression")) == "regression"


def test_retry_time_does_not_discard_the_timed_out_attempt():
    report = dict(dataset="books", records=4000, fanout=128, cap_mode="wide", arm="provable", repetition=0)
    attempts = [dict(report, status="CASE_TIMEOUT", elapsed_seconds=120),
                dict(report, status="COMPLETE", elapsed_seconds=42),
                dict(report, arm="separator", status="COMPLETE", elapsed_seconds=2)]
    selected = worker_attempts(dict(workers=attempts), report)
    assert sum(event["elapsed_seconds"] for event in selected) == 162
    assert len(selected) == 2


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


def test_stage_registry_rejects_equal_identity_with_changed_cost_or_allocation():
    stage = dict(stage_id="same", plan=dict(compiled_identity=dict(width=3)),
        native_gates=10, logical_gates=4, t_count=2, native_operations={"x": 8, "t": 2},
        logical_operations={"x": 4}, components={"arithmetic": 10},
        allocation_events=[dict(op="alloc", width=2), dict(op="free", width=2)])
    registry = {}
    register_stage(registry, "context", stage)
    register_stage(registry, "context", deepcopy(stage))
    assert len(registry) == 1
    for field in ("native_gates", "logical_gates", "t_count", "native_operations",
                  "logical_operations", "components", "allocation_events"):
        changed = deepcopy(stage)
        changed[field] = 999
        with pytest.raises(AssertionError, match="reused stage ledger"):
            register_stage(registry, "context", changed)
    changed = deepcopy(stage)
    changed["plan"]["compiled_identity"]["width"] = 4
    with pytest.raises(AssertionError, match="stage identities"):
        register_stage(registry, "context", changed)
    register_stage(registry, "different context", changed)
    assert len(registry) == 2


def test_export_roundtrip_independently_rechecks_real_worker_checkpoints(tmp_path):
    records = Records((0, 1, 1, 3), key_width=2)
    study = tmp_path / "study"
    study.mkdir()
    path = study / "input.json"
    path.write_bytes(canonical(records.to_dict()))
    hashes, runtime = source_hashes(), circuit_runtime()
    workload = make_workload(records, 8, 43)
    folder = study / "cases" / "unit_scope" / "4_3" / "wide" / "0" / "certified-learned"
    job = dict(output=str(folder), study_output=str(study), source_hashes=hashes,
        runtime=runtime, records_file=str(path), records_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        records_fingerprint=records.fingerprint, workload_fingerprint=workload["fingerprint"], dataset="unit_only",
        source={}, arm="certified-learned", search_policy="certified-learned", fitter="bucket", fanout=3,
        leaf_capacity=2, candidate_budget=4, effective_budget=4, model_fit_limit=100000,
        proposal_limit=40, bound_analysis_limit=40, lookahead=2, refinement_steps=2, steps=2,
        query_count=8, sample_seed=42, query_seed=43, epsilon=1e-6, max_qubits=10000,
        max_native_gates=0, cap_mode="wide", repetition=0,
        evidence_scope="UNIT_TEST_NOT_PERFORMANCE", independent_cold_cache=True,
        circuit_cache_dir=str(folder / "cold_profile_cache"))
    result = _launch(job, time.monotonic() + 60, timeout=45, rss_gb=2)
    assert result["status"] == "COMPLETE", (folder / "worker.log").read_text()
    _save_checked(study / "manifest.json", dict(identity=dict(source_hashes=hashes, runtime=runtime)))
    _save_checked(study / "runtime.json", dict(status="COMPLETE", workers=[]))
    (study / "native_preflight").mkdir()
    _save_checked(study / "native_preflight" / "result.json", dict(preflight="PASS", source_hashes=hashes))
    output = tmp_path / "evidence"
    statistics = export(study, output)
    assert statistics["checked"] > 0
    assert statistics["false_bounds"] == 0
    with gzip.open(output / "identifiers.jsonl.gz", "rt") as stream:
        identifiers = json.loads(next(stream))["identifiers"]
    with gzip.open(output / "candidate_audit.jsonl.gz", "rt") as stream:
        rows = restore_rows([json.loads(line) for line in stream], identifiers)
    complete = next(row for row in rows if "actual_operations" in row)
    checkpoint = folder / "checkpoints" / complete["proposal"]["canonical_layout_identifier"] / "point.json"
    saved = _read_checked(checkpoint)
    saved["profile"]["metrics"]["peak_qubits"] += 1
    _save_checked(checkpoint, saved)
    with pytest.raises(AssertionError, match="False pre-evaluation interval"):
        export(study, tmp_path / "mutated_evidence")
    saved["profile"]["metrics"]["peak_qubits"] -= 1
    _save_checked(checkpoint, saved)
    _save_checked(folder / "worker_status.json", dict(status="CASE_TIMEOUT"))
    partial_output = tmp_path / "partial_evidence"
    partial_statistics = export(study, partial_output)
    assert partial_statistics["checked"] == 0
    partial = _read_checked(partial_output / "coverage.json")["incomplete_workers"]
    assert len(partial) == 1
    assert partial[0]["checked_predictions"] > 0
    assert partial[0]["worker_outcome"]["status"] == "CASE_TIMEOUT"
