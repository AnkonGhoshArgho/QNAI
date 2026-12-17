import bisect
from dataclasses import replace
import json

import pytest

from qnai import adaptive_build
from qnai.crossover import fingerprint, make_workload, source_hashes
from qnai.layout_search import DiverseSearch
from qnai.profile_cache import ProfileCache
from qnli_v3.adaptive import AdaptivePolicy
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import BuilderConfig, Records, Snapshot, build_snapshot, layout_from_snapshot
from qnli_v3.validation import ideal_range, pack, point_answer, sparse_evolve, state_error


def search_fixture(limit=16, **overrides):
    records = Records(tuple(range(32)), key_width=6)
    config = BuilderConfig(fanouts=(4,), leaf_capacity=2, precisions=(0,))
    baseline = build_snapshot(records, config=config, learned=False)
    baseline = replace(baseline, layout=layout_from_snapshot(baseline))
    policy = AdaptivePolicy(fanout_choices=(4,), fallback_fanout=4, leaf_capacity=2,
        max_evaluations=limit, max_proposals=8 * limit, max_model_fits=10000,
        refinement_steps=1, **overrides)
    return records, config, baseline, policy


def conservative_cost(layout, snapshot):
    learned = sum(node.model is not None for node in snapshot.nodes)
    return dict(status="FEASIBLE", objective_native_gates=1000 + 10 * learned,
        peak_qubits=100 + learned, learned_nodes=learned, tree_height=snapshot.height,
        canonical_layout_identifier=fingerprint(layout.root.to_dict()), operations={})


def test_small_budget_covers_level_cohorts_and_shorter_trees_before_refinement():
    records, config, baseline, policy = search_fixture(limit=8)
    search = DiverseSearch(records, config, policy, baseline, conservative_cost)
    report = search.run()
    evaluated = [row for row in report["proposals"] if row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"]
    assert len(evaluated) == 8
    assert any(row["learned_nodes"] > 1 and row["tree_height"] < baseline.height for row in evaluated)
    assert any(row["source"] == "learned_leaf_cohort" for row in evaluated)
    assert any(row["source"].startswith("refine_") for row in evaluated)
    assert min(evaluated, key=lambda row: row["objective_native_gates"])["learned_nodes"] == 0
    assert all(row["certification_status"] == "PASS" and row["correction_bounds"] for row in evaluated)


def test_refinement_considers_multiple_learned_nodes_even_when_separator_wins():
    records, config, baseline, policy = search_fixture(limit=32)
    search = DiverseSearch(records, config, policy, baseline, conservative_cost)
    report = search.run()
    costs = {row["canonical_layout_identifier"]: row for row in report["proposals"]
             if row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"}
    parents = {row.get("details", {}).get("parent_layout") for row in report["proposals"]}
    assert any(identity in costs and costs[identity]["learned_nodes"] > 1 for identity in parents)
    assert report["evaluation_count"] <= 32
    assert any(row["status"] == "DUPLICATE" and row.get("reason") for row in report["proposals"])
    assert any(row["source"] == "refine_contiguous_model_cohort" for row in report["proposals"])


def test_fit_rejections_are_recorded_without_discarding_separator():
    records, config, baseline, policy = search_fixture(limit=8)
    policy = replace(policy, max_model_fits=1)
    search = DiverseSearch(records, config, policy, baseline, conservative_cost)
    report = search.run()
    assert report["model_fit_evaluations"] <= 1
    assert any(row.get("reason") == "MODEL_FIT_WORK_LIMIT" for row in report["proposals"])
    assert report["proposals"][0]["learned_nodes"] == 0
    assert report["proposals"][0]["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"


def test_certified_resource_bottleneck_refinement_preserves_all_threshold_ranks():
    records = Records((0, 1, 4, 10, 11, 30, 32, 63), key_width=6)
    config = BuilderConfig(fanouts=(4,), leaf_capacity=2, precisions=(0,))
    baseline = build_snapshot(records, config=config, learned=False)
    baseline = replace(baseline, layout=layout_from_snapshot(baseline))
    policy = AdaptivePolicy(fanout_choices=(4,), fallback_fanout=4, leaf_capacity=2,
        max_evaluations=32, max_proposals=256, max_model_fits=10000)
    def evaluate(layout, snapshot):
        for threshold in range(65):
            assert snapshot.rank(threshold) == bisect.bisect_left(records.keys, threshold)
        assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
        return conservative_cost(layout, snapshot)
    report = DiverseSearch(records, config, policy, baseline, evaluate).run()
    refined = [row for row in report["proposals"] if "bottleneck" in row["source"]]
    assert refined
    assert all(row["details"]["reason"] and row["details"]["cohort_nodes"] > 0 for row in refined)
    assert any(row["source"] == "refine_correction_bottleneck_split" for row in refined)


def test_certificate_rejection_keeps_reason_and_exact_fallback():
    records, config, baseline, policy = search_fixture(limit=8)
    config = replace(config, max_window=1)
    search = DiverseSearch(records, config, policy, baseline, conservative_cost)
    report = search.run()
    assert any(row["status"] == "REJECTED_CERTIFICATE" and "not truncated" in row["reason"]
               for row in report["proposals"])


def test_frozen_resource_cache_reuses_across_search_work_budgets(tmp_path, monkeypatch):
    records = Records((0, 2, 3, 7), key_width=3)
    args = dict(fanout=2, leaf_capacity=2, precision=0, epsilon=1e-6,
        candidate_limit=1, model_fit_limit=1, refinement_steps=0, max_qubits=10000,
        max_native_gates=0, workload=make_workload(records, 8, 43), cost_cache_dir=tmp_path)
    _, first = adaptive_build.select_snapshot(records, **args)
    def fail(*args, **kwargs):
        raise AssertionError("The identical frozen circuit was counted again")
    monkeypatch.setattr(adaptive_build, "count_resources", fail)
    _, second = adaptive_build.select_snapshot(records, **dict(args, model_fit_limit=100,
        refinement_steps=2, search_policy="legacy"))
    assert first["candidates"] == second["candidates"]
    assert second["circuit_cache_hits"] == 2


def test_selection_reports_effective_work_limits_consistently():
    records = Records((0, 2, 3, 7), key_width=3)
    _, report = adaptive_build.select_snapshot(records, fanout=2, leaf_capacity=2,
        precision=0, epsilon=1e-6, candidate_limit=8, model_fit_limit=1000,
        refinement_steps=1, max_qubits=10000, max_native_gates=0,
        workload=make_workload(records, 8, 43))
    assert report["policy"] == report["search"]["policy"]
    assert report["policy"]["max_layouts"] == report["policy"]["max_evaluations"] == 8
    assert report["policy"]["max_proposals"] == 64
    assert report["search"]["proposal_count"] <= report["policy"]["max_proposals"]


def test_circuit_cache_rejects_corruption_and_separates_model_coefficients(tmp_path):
    records = Records((1, 2, 7), key_width=3)
    snapshot = build_snapshot(records, learned=False)
    cache = ProfileCache(tmp_path, hashes=source_hashes(), records_id=records.fingerprint,
        workload_id="workload", memory={}, epsilon=1e-6)
    profile = dict(query_metadata=dict(snapshot_hash=snapshot.snapshot_hash), metrics=dict(native_gates=3))
    cache.save(snapshot, "point", profile)
    assert cache.load(snapshot, "point")["metrics"]["native_gates"] == 3
    learned = build_snapshot(records, learned=True)
    assert cache.load(learned, "point") is None
    path = next(tmp_path.glob("*/*/point.json"))
    saved = json.loads(path.read_text())
    saved["profile"]["metrics"]["native_gates"] += 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="corrupted"):
        cache.load(snapshot, "point")


def test_circuit_cache_separates_installed_compiler_versions(tmp_path, monkeypatch):
    import qnai.profile_cache as module
    records = Records((1, 2, 7), key_width=3)
    snapshot = build_snapshot(records, learned=False)
    args = dict(hashes=source_hashes(), records_id=records.fingerprint,
        workload_id="workload", memory={}, epsilon=1e-6)
    first = ProfileCache(tmp_path, **args)
    first.save(snapshot, "point", dict(query_metadata=dict(snapshot_hash=snapshot.snapshot_hash)))
    runtime = module.circuit_runtime()
    monkeypatch.setattr(module, "circuit_runtime", lambda: dict(runtime, qiskit="different-version"))
    assert ProfileCache(tmp_path, **args).load(snapshot, "point") is None


def test_historical_import_rejects_a_different_installed_compiler(tmp_path):
    from qnai.builder_study import HistoricalProfiles
    from qnai.profile_cache import circuit_runtime
    runtime = circuit_runtime()
    (tmp_path / "manifest.json").write_text(json.dumps(dict(source_hashes=source_hashes(),
        python=runtime["python"], numpy=runtime["numpy"], qiskit="different-version")))
    records = Records((1,), key_width=1)
    with pytest.raises(ValueError, match="different Python, NumPy or Qiskit"):
        HistoricalProfiles(tmp_path, "books", 2, records, make_workload(records, 8, 43), BuilderConfig())


@pytest.mark.parametrize("keys", [(), (1,), (0, 0, 1, 3), (0, 1, 1, 1, 2, 3, 3, 3)])
def test_diverse_candidates_preserve_rank_and_frozen_certificates(keys):
    records = Records(keys, key_width=2)
    config = BuilderConfig(fanouts=(2,), leaf_capacity=1, precisions=(0,))
    baseline = build_snapshot(records, config=config, learned=False)
    baseline = replace(baseline, layout=layout_from_snapshot(baseline))
    policy = AdaptivePolicy(fanout_choices=(2,), fallback_fanout=2,
        leaf_capacity=1, max_evaluations=12, max_proposals=96, max_model_fits=1000)
    snapshots = []
    def evaluate(layout, snapshot):
        snapshots.append(snapshot)
        return conservative_cost(layout, snapshot)
    DiverseSearch(records, config, policy, baseline, evaluate).run()
    for snapshot in snapshots:
        assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
        for threshold in range(8):
            expected = bisect.bisect_left(keys, threshold) if threshold <= 4 else 0
            assert snapshot.rank(threshold) == expected


def test_selected_diverse_circuits_preserve_complex_coherence_and_cleanup():
    records = Records((0, 1, 1, 3), (3, 2, 1, 0), 2, 2)
    snapshot, _ = adaptive_build.select_snapshot(records, fanout=2, leaf_capacity=1,
        precision=0, epsilon=1e-6, candidate_limit=8, model_fit_limit=1000,
        refinement_steps=1, max_qubits=10000, max_native_gates=0,
        workload=make_workload(records, 8, 43))
    for build in (build_point, build_range):
        query = build(snapshot)
        initial, expected = {}, {}
        for a, b, amplitude in ((0, 1, 0.6), (2, 3, 0.8j)):
            if build is build_point:
                source = pack(query.registers["query"], a) | pack(query.registers["answer"], b)
                target = pack(query.registers["query"], a) | pack(query.registers["answer"], b ^ point_answer(records, a))
                expected[target] = amplitude
            else:
                source = pack(query.registers["lower"], a) | pack(query.registers["upper"], b)
                for target, weight in ideal_range(query, snapshot, a, b).items():
                    expected[target] = amplitude * weight
            initial[source] = amplitude
        assert state_error(sparse_evolve(query.circuit, initial, timeout=120), expected) < 1e-6
