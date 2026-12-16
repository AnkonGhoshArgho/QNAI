import bisect
from dataclasses import replace
import json
import hashlib
import struct

import pytest

from qnli_v3.benchmark import matched_matrix
from qnli_v3.construction import propose_candidates
from qnli_v3.execution import measure_candidate
from qnli_v3.model import Records
from qnli_v3.planner import CandidateSpec, candidate_cost, evaluate_candidate, plan
from qnli_v3.workloads import query_workload


@pytest.mark.parametrize("keys,width", [([], 1), ([0, 1], 1), ([1] * 8, 2), ([0, 2, 2, 3], 2), ([0, (1 << 64) - 1], 64)])
def test_frozen_workloads_cover_domain_without_transforming_keys(keys, width):
    records = Records(keys, key_width=width)
    workload = query_workload(records, 20, 33)
    assert workload == query_workload(records, 20, 33)
    assert workload["point_present"] + workload["point_absent"] == 20
    assert len(workload["points"]) == len(workload["ranges"]) == 20
    for row in workload["ranges"]:
        count = bisect.bisect_right(keys, row["upper"]) - bisect.bisect_left(keys, row["lower"]) if row["lower"] <= row["upper"] else 0
        assert row["matches"] == count
    for seed in (True, -1, 1.5):
        with pytest.raises(ValueError):
            query_workload(records, seed=seed)


def test_candidate_generation_preserves_requested_choices_and_full_omitted_specs(tmp_path):
    records = Records([0, 1, 3], key_width=2)
    specs, proposals = propose_candidates(records, adaptive=False, fanouts=(2, 3),
        precisions=(0, 2), leaf_capacities=(1,), auto_tiles=False, tile_sizes=(2,),
        corrections=("count",), traversals=("path", "level_id"), compressions=("delta",))
    assert {s.fanouts for s in specs} == {(2,), (3,)}
    assert all(s.correction == "count" for s in specs)
    assert all(s.compression == "raw" for s in specs if s.access == "direct")
    assert {s.traversal for s in specs} == {"path", "level_id"}
    report = plan(records, specs, tmp_path, candidate_limit=1, range_calls=0, proposal_report=proposals)
    saved = json.loads((tmp_path / "proposed_candidates.json").read_text())
    assert len(saved["candidate_specs"]) == len(specs)
    assert report["omitted_by_candidate_limit"] == len(specs) - 1


def test_cost_ties_include_depth_storage_and_canonical_identifier():
    base = dict(status="CERTIFIED_FEASIBLE", objective_native_gates=5, peak_qubits=3,
                objective_depth=4, classical_storage_bytes=2, canonical_layout_identifier="b")
    assert candidate_cost(dict(base, objective_depth=3)) < candidate_cost(base)
    assert candidate_cost(dict(base, classical_storage_bytes=1)) < candidate_cost(base)
    assert candidate_cost(dict(base, canonical_layout_identifier="a")) < candidate_cost(base)
    assert candidate_cost(dict(status="REJECTED")) is None


def test_matched_matrix_and_explicit_cpu_timing(tmp_path):
    records = Records([0, 1, 1], [2, 0, 1], 1, 2)
    output = tmp_path / "matrix"
    report = matched_matrix(records, output, budget_per_arm=1, ablations=False,
        proposal_settings=dict(adaptive=False, fanouts=(2,), precisions=(0,), leaf_capacities=(2,),
                               auto_tiles=False, tile_sizes=(1,), compressions=("raw",)),
        compile_settings=dict(range_calls=0, max_qubits=1024))
    assert len(report["arms"]) == 4
    assert all(len(arm["evaluated"]) == 1 and arm["selected"] == 0 for arm in report["arms"].values())
    folder = output / "separator_direct" / "candidate_0000"
    timing = measure_candidate(folder, tmp_path / "timing.json", query_count=3, repetitions=1, warmup=0)
    row = timing["operations"]["point"]
    assert row["status"] == "MEASURED_AND_VALIDATED"
    assert row["throughput_queries_per_second"] > 0
    assert timing["hardware_throughput"] is None
    skipped = measure_candidate(folder, tmp_path / "skipped.json", max_logical_gates=1)
    assert skipped["operations"]["point"]["status"] == "SKIPPED_GATE_CAP"
    assert json.loads((tmp_path / "skipped.json").read_text()) == skipped


def test_native_default_range_plan_can_be_rebuilt_with_frozen_phases(tmp_path):
    from qnli_v3.execution import rebuild_query
    from qnli_v3.model import Snapshot
    records = Records([0, 1, 1], key_width=1)
    result = evaluate_candidate(records, CandidateSpec(learned=False), tmp_path, epsilon=.1, point_calls=0)
    assert result["status"] == "CERTIFIED_FEASIBLE", result
    snapshot = Snapshot.load(tmp_path / "snapshot.json")
    query = rebuild_query(snapshot, result, "range")
    assert len(query.circuit.data) == result["operations"]["range"]["logical_gates"]
    assert query.metadata["preparation"]["phase_plan"] == result["operations"]["range"]["query_metadata"]["preparation"]["phase_plan"]


def test_source_verification_cache_is_bound_to_official_content_and_file(tmp_path, monkeypatch):
    from qnli_v3 import datasets
    path = tmp_path / "fixture"
    values = [1, 1, 3, (1 << 64) - 1]
    raw = struct.pack("<Q4Q", len(values), *values)
    path.write_bytes(raw)
    checksum = hashlib.md5(raw, usedforsecurity=False).hexdigest()
    monkeypatch.setitem(datasets.SOURCES, path.name, (len(values), 64, checksum, None))
    source = datasets.verify_source(path, path.name)
    records, provenance = datasets.sample_source(path, 4, source=source)
    assert list(records.keys) == values
    assert provenance["key_transform"] == "NONE"
    with pytest.raises(ValueError, match="Cached verification"):
        datasets.sample_source(path, 2, source=dict(source))
    other = tmp_path / "other"
    other.write_bytes(raw)
    with pytest.raises(ValueError, match="Cached verification"):
        datasets.sample_source(other, 2, name=path.name, source=source)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Cached verification"):
        datasets.sample_source(path, 2, source=source)
    for seed in (-1, True, .5):
        with pytest.raises(ValueError, match="seed"):
            datasets.sample_source(path, 2, seed=seed)
