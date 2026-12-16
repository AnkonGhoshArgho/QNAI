import bisect
from dataclasses import asdict
import json

import pytest

import qnli_v3.planner as planner_module
import qnli_v3.benchmark as benchmark_module
from qnli_v3.adaptive import AdaptivePolicy
from qnli_v3.benchmark import matched_matrix
from qnli_v3.circuits import build_point
from qnli_v3.construction import propose_candidates
from qnli_v3.model import BuilderConfig, LayoutSpec, Records, Snapshot, TreeSpec, build_snapshot
from qnli_v3.planner import CandidateSpec, plan
from qnli_v3.validation import pack, permutation
from qnli_v3.workloads import query_workload


@pytest.mark.parametrize("traversal", ["path", "full_id", "level_id"])
@pytest.mark.parametrize("correction", ["binary", "count"])
def test_independent_irregular_mixed_tree_point_circuit(traversal, correction):
    records = Records((0, 1, 1, 3, 5, 7), (0, 1, 3, 2, 3, 1), 3, 2)
    root = TreeSpec(0, 6, (
        TreeSpec(0, 1, learned=False),
        TreeSpec(1, 4, (TreeSpec(1, 3, learned=True, precision=2), TreeSpec(3, 4, learned=False)), learned=True, precision=1),
        TreeSpec(4, 6, learned=True, precision=0),
    ), learned=True, precision=3)
    query = build_point(build_snapshot(records, layout=LayoutSpec(root)), traversal=traversal, correction=correction)
    for key in range(8):
        position = bisect.bisect_left(records.keys, key)
        answer = 0
        if position < records.n and records.keys[position] == key:
            answer = 1 | (position << 1) | (records.payloads[position] << (1 + records.q))
        for initial in (0, 37, 63):
            source = pack(query.registers["query"], key) | pack(query.registers["answer"], initial)
            expected = pack(query.registers["query"], key) | pack(query.registers["answer"], initial ^ answer)
            assert permutation(query.circuit, source) == expected


def test_direct_count_request_is_preserved_in_candidate_grid():
    specs, report = propose_candidates(Records((0, 1), key_width=1), fanouts=(2,), leaf_capacities=(2,), precisions=(0,), adaptive=False, auto_tiles=False, corrections=("count",))
    assert specs
    assert all(spec.access == "direct" and spec.correction == "count" for spec in specs)
    assert report["complete_proposed_specs"] == len(specs)


def fake_result(records, spec, output, accepted, cost=10):
    output.mkdir(parents=True, exist_ok=True)
    result = {"spec": asdict(spec), "status": "REJECTED", "reason": "deliberate fixture rejection"}
    if accepted:
        snapshot = build_snapshot(records, leaf_capacity=spec.leaf_capacity, learned=spec.learned)
        snapshot.save(output / "snapshot.json")
        result.update(status="CERTIFIED_FEASIBLE", objective_native_gates=cost, peak_qubits=10, objective_depth=20, classical_storage_bytes=30, canonical_layout_identifier=spec.identifier, snapshot_hash=snapshot.snapshot_hash)
    return result


def test_planner_releases_reserve_if_no_initial_seed_is_feasible(tmp_path, monkeypatch):
    records = Records((0, 1), key_width=1)
    proposed = [CandidateSpec(leaf_capacity=1, learned=False), CandidateSpec(leaf_capacity=3, learned=False), CandidateSpec(leaf_capacity=2, learned=True)]
    calls = []

    def evaluate(records, spec, output, **settings):
        calls.append(spec.leaf_capacity)
        return fake_result(records, spec, output, spec.leaf_capacity == 3)

    monkeypatch.setattr(planner_module, "evaluate_candidate", evaluate)
    report = plan(records, proposed, tmp_path, candidate_limit=3, refinement_budget=1, refinement_policy=AdaptivePolicy(max_evaluations=2, max_layouts=3, max_proposals=8), range_calls=0)
    assert calls == [1, 2, 3]
    assert report["status"] == "SELECTED"
    assert report["selected_candidate"] == 1


def test_refinement_seed_uses_frozen_cached_cost_not_recompilation(tmp_path, monkeypatch):
    records = Records((0, 1), key_width=1)
    calls = []

    def evaluate(records, spec, output, **settings):
        calls.append(spec)
        return fake_result(records, spec, output, True, cost=5 if spec.learned else 10)

    monkeypatch.setattr(planner_module, "evaluate_candidate", evaluate)
    report = plan(records, [CandidateSpec(learned=False)], tmp_path, candidate_limit=2, refinement_budget=1, refinement_policy=AdaptivePolicy(precision_choices=(0,), max_evaluations=2, max_layouts=3, max_proposals=8), range_calls=0)
    assert len(calls) == 2
    assert calls[0].learned is False
    assert calls[1].learned is True
    assert report["evaluated"][report["selected_candidate"]]["objective_native_gates"] == 5


def test_query_workloads_are_deterministic_and_count_actual_duplicates():
    records = Records((0, 0, 1, 7, 7), key_width=3)
    first = query_workload(records, count=16, seed=123)
    second = query_workload(records, count=16, seed=123)
    assert first == second
    assert len(first["points"]) == len(first["ranges"]) == 16
    assert first["point_present"] + first["point_absent"] == 16
    for row in first["ranges"]:
        assert row["matches"] == sum(row["lower"] <= key <= row["upper"] for key in records.keys)
    for invalid in (True, -1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="seed"):
            query_workload(records, seed=invalid)


def benchmark_fixture_result(records, spec, output, changed=False, **settings):
    output.mkdir(parents=True, exist_ok=True)
    config = BuilderConfig(fanouts=spec.fanouts, leaf_capacity=spec.leaf_capacity, precisions=spec.precisions, precision_policy=spec.precision_policy)
    layout = LayoutSpec.from_dict(spec.layout) if spec.layout is not None else None
    snapshot = build_snapshot(records, config=config, learned=spec.learned, layout=layout)
    if changed and spec.learned and spec.traversal == "full_id":
        snapshot = build_snapshot(records, config=config, learned=False)
    snapshot.save(output / "snapshot.json")
    return dict(spec=asdict(spec), status="CERTIFIED_FEASIBLE", objective_native_gates=1 if spec.correction == "count" else 2,
                peak_qubits=3, objective_depth=4, classical_storage_bytes=5, canonical_layout_identifier=spec.identifier)


def test_matched_matrix_selects_each_arm_and_freezes_every_ablation(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_module, "evaluate_candidate", benchmark_fixture_result)
    report = matched_matrix(Records((0, 1, 1), key_width=1), tmp_path, budget_per_arm=2,
        proposal_settings=dict(adaptive=False, fanouts=(2,), precisions=(0,), leaf_capacities=(2,),
                               auto_tiles=False, tile_sizes=(1,), compressions=("raw",)))
    assert set(report["arms"]) == {"separator_direct", "separator_tile", "learned_direct", "learned_tile"}
    assert all(arm["selected"] == 1 for arm in report["arms"].values())
    assert len(report["ablations"]) == 20
    assert report["hardware_throughput"] is None
    for arm, values in report["arms"].items():
        frozen = Snapshot.load(tmp_path / arm / f"candidate_{values['selected']:04d}" / "snapshot.json")
        variants = [row for row in report["ablations"] if row["arm"] == arm]
        assert {row["variant"] for row in variants} == {"full_id", "level_id", "recursive_range", "calibrated_range", "select_swap"}
        for row in variants:
            restored = Snapshot.load(tmp_path / "ablations" / arm / row["variant"] / "snapshot.json")
            assert restored.nodes == frozen.nodes


def test_matched_matrix_rejects_ablation_that_changes_frozen_model(tmp_path, monkeypatch):
    def evaluate(records, spec, output, **settings):
        return benchmark_fixture_result(records, spec, output, changed=True, **settings)

    monkeypatch.setattr(benchmark_module, "evaluate_candidate", evaluate)
    with pytest.raises(ValueError, match="changed the frozen topology or model coefficients"):
        matched_matrix(Records((0, 1, 1), key_width=1), tmp_path, budget_per_arm=1,
            proposal_settings=dict(adaptive=False, fanouts=(2,), precisions=(0,), leaf_capacities=(2,),
                                   auto_tiles=False, tile_sizes=(1,), compressions=("raw",)))


def test_benchmark_reuses_materialized_size_generator_for_all_sources(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark_module, "verify_source", lambda path, name: {})

    def sample(path, count, seed, source):
        calls.append((path.name, count, seed))
        return Records(tuple(range(count)), key_width=2), {}

    monkeypatch.setattr(benchmark_module, "sample_source", sample)
    monkeypatch.setattr(benchmark_module, "matched_matrix", lambda *args, **settings: {"arms": {}})
    report = benchmark_module.benchmark_sources([tmp_path / "first", tmp_path / "second"],
        (value for value in (1, 2)), tmp_path / "result", sample_seed=7)
    assert calls == [("first", 1, 7), ("first", 2, 7), ("second", 1, 7), ("second", 2, 7)]
    assert len(report["cases"]) == 4


def test_books_entry_point_delegates_to_verified_source_sampler(tmp_path, monkeypatch):
    from qnli_v3 import cli, datasets
    calls = []

    def sample(path, count, seed, name):
        calls.append((path, count, seed, name))
        return Records((0,), key_width=32), {"verified": True}

    monkeypatch.setattr(datasets, "sample_source", sample)
    records, source = cli.load_books(tmp_path / "books", 1, 17)
    assert records.keys == (0,) and source == {"verified": True}
    assert calls == [(tmp_path / "books", 1, 17, "books_200M_uint32")]
    for invalid in (0, True, -1, 1.5):
        with pytest.raises(ValueError, match="positive"):
            cli.load_books(tmp_path / "books", invalid, 17)


def test_cli_refinement_callback_budget_includes_cached_seed(tmp_path, monkeypatch):
    from qnli_v3 import cli, construction
    source = tmp_path / "records.json"
    source.write_text(json.dumps(Records((0, 1), key_width=1).to_dict()))
    monkeypatch.setattr(construction, "propose_candidates", lambda *args, **settings: ([CandidateSpec(learned=False)], {}))
    observed = []

    def select(records, specs, output, **settings):
        observed.append(settings)
        return dict(status="SELECTED", selected_candidate=0, proposed_candidates=1,
                    omitted_by_candidate_limit=0, evaluated=[])

    monkeypatch.setattr(cli, "plan", select)
    assert cli.main(["build", "--input", str(source), "--output", str(tmp_path / "run"),
                     "--refinement-budget", "1", "--candidate-limit", "2"]) == 0
    assert observed[0]["refinement_budget"] == 1
    assert observed[0]["refinement_policy"].max_evaluations == 2
