import hashlib
import json
import time

import pytest

from qnai.crossover import canonical, fingerprint, make_workload, source_hashes
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import (_launch, _read_checked, _save_checked, check_source_identity,
                                 fixed_topology_control, main)
from qnai.resource_bounds import ResourceModel
from qnli_v3.model import BuilderConfig, Records, build_snapshot, layout_from_snapshot
from dataclasses import replace


def test_study_checksum_rejects_modified_metadata(tmp_path):
    path = tmp_path / "result.json"
    _save_checked(path, {"status": "COMPLETE", "gates": 100})
    assert _read_checked(path)["gates"] == 100
    raw = json.loads(path.read_text())
    raw["gates"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="checksum"):
        _read_checked(path)


@pytest.mark.parametrize("extra", [
    ["--epsilon", "nan"], ["--epsilon", "0"], ["--sample-seed", "-1"],
    ["--cases", "1000:1"], ["--cases", "1000:16", "1000:16"],
    ["--bound-analysis-limit", "-1"], ["--case-timeout", "0"],
])
def test_invalid_study_configuration_fails_before_starting_a_worker(tmp_path, extra):
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path / "never-started"), *extra])
    assert error.value.code == 2
    assert not (tmp_path / "never-started").exists()


def test_worker_timeout_is_explicit_and_preserves_outcome(tmp_path):
    job = dict(output=str(tmp_path), source_hashes=source_hashes(), runtime=circuit_runtime(),
               native_preflight=True, epsilon=1e-10)
    result = _launch(job, time.monotonic() + 20, timeout=0.01, rss_gb=1)
    assert result["status"] == "CASE_TIMEOUT"
    assert _read_checked(tmp_path / "worker_status.json")["status"] == "CASE_TIMEOUT"


def test_real_worker_process_counts_both_queries_and_saves_replayable_evidence(tmp_path):
    records = Records((0, 1, 1, 3), key_width=2)
    record_path = tmp_path / "input.json"
    record_path.write_bytes(canonical(records.to_dict()))
    workload = make_workload(records, 8, 43)
    folder = tmp_path / "worker"
    job = dict(output=str(folder), study_output=str(tmp_path), source_hashes=source_hashes(),
        runtime=circuit_runtime(), records_file=str(record_path),
        records_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        records_fingerprint=records.fingerprint, workload_fingerprint=workload["fingerprint"],
        dataset="mathematical_test_only", source={}, arm="provable", fanout=2, leaf_capacity=2,
        candidate_budget=4, model_fit_limit=1000, proposal_limit=32, bound_analysis_limit=32,
        lookahead=4, refinement_steps=1, query_count=8, sample_seed=42, query_seed=43,
        epsilon=1e-6, max_qubits=10000, max_native_gates=0,
        evidence_scope="UNIT_TEST_NOT_PERFORMANCE")
    outcome = _launch(job, time.monotonic() + 60, timeout=45, rss_gb=2)
    assert outcome["status"] == "COMPLETE", (folder / "worker.log").read_text()
    report = _read_checked(folder / "result.json")
    assert set(report["operations"]) == {"point", "range"}
    assert report["selection"]["search"]["false_certifications"] == 0
    assert report["hardware_execution"] is False
    assert report["hardware_throughput"] is None
    for metrics in report["operations"].values():
        assert sum(metrics["disjoint_component_native_gates"].values()) == metrics["native_gates"]
    assert (folder / "selected_snapshot.json").exists()


def test_accuracy_mismatch_cannot_reuse_a_certified_cost_shell():
    records = Records((0, 1), key_width=1)
    snapshot = build_snapshot(records)
    with pytest.raises(ValueError, match="accuracy"):
        ResourceModel(records, epsilon=1e-6).analyze(snapshot)


def test_empty_workload_is_defined_and_deterministic():
    records = Records((), key_width=3)
    first = make_workload(records, 64, 43)
    assert first == make_workload(records, 64, 43)
    assert len(first["points"]) == len(first["ranges"]) == 64
    assert all(0 <= x < 8 for x in first["points"])
    assert all(0 <= a < 8 and 0 <= b < 8 for a, b in first["ranges"])


def test_model_removal_preserves_partition_and_reuses_exact_frozen_control(tmp_path):
    records = Records((0, 1, 1, 3), key_width=2)
    snapshot = build_snapshot(records, learned=True, config=BuilderConfig(
        fanouts=(2,), leaf_capacity=1, precisions=(0,), epsilon=1e-6))
    snapshot = replace(snapshot, layout=layout_from_snapshot(snapshot))
    workload = make_workload(records, 8, 43)
    first = fixed_topology_control(snapshot, workload, tmp_path)
    second = fixed_topology_control(snapshot, workload, tmp_path)
    assert first["topology_preserved"] is True
    assert first["learned_nodes"] == 0
    assert first["objective_native_gates"] == second["objective_native_gates"]
    assert second["profile_cache_hits"] == 2


def test_crossover_search_policy_alias_preserves_the_existing_default():
    from qnai.crossover import _parser
    assert _parser().parse_args([]).adaptive_search == "diverse"
    assert _parser().parse_args(["--search-policy", "provable"]).adaptive_search == "provable"


def test_verified_source_identity_interoperates_with_both_types_and_rejects_mutation(tmp_path):
    from qnli_v3.datasets import _identity
    path = tmp_path / "source"
    path.write_bytes(b"unchanged")
    identity = _identity(path)
    assert isinstance(identity, tuple)
    check_source_identity(path, identity)
    check_source_identity(path, list(identity))
    path.write_bytes(b"changed source bytes")
    with pytest.raises(ValueError, match="source changed"):
        check_source_identity(path, identity)


def test_parent_failure_records_terminal_status_instead_of_stale_running(tmp_path, monkeypatch):
    import qnai.provable_study as study
    observed = []
    def fail(argv, session):
        session.update(output=tmp_path, checkpoint=lambda status: observed.append(status))
        raise ValueError("deliberate source guard failure")
    monkeypatch.setattr(study, "_main", fail)
    with pytest.raises(ValueError, match="source guard"):
        study.main([])
    assert observed == ["FAILED"]
    assert study._read_checked(tmp_path / "study_failure.json")["status"] == "FAILED"
