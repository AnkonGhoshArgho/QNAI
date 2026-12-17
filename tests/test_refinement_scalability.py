from qnai.certified_search import candidate_identity, replay_candidate, with_models
from qnai.resource_bounds import ResourceModel, validate_actual
from qnli_v3.model import BuilderConfig, LayoutSpec, Records, TreeSpec, build_snapshot
from tests.test_compiled_identity import collision_pair, complete_counts
from tests.test_certified_search import select


def test_bounded_fragment_eviction_recomputes_exactly_in_both_orders():
    a, b = collision_pair()
    model = ResourceModel(a.records, epsilon=1e-6, max_fragments=1, max_fragment_rows=2)
    for snapshot in (a, b, a):
        bounds = model.analyze(snapshot)
        validate_actual(bounds, dict(operations=complete_counts(snapshot)))
        assert len(model.fragments) <= 1
        assert model.fragment_rows <= 2
    assert model.evictions > 0


def test_compact_replay_preserves_model_numbers_and_correction_contracts():
    records = Records(tuple(range(1, 8)), key_width=3)
    config = BuilderConfig(fanouts=(3,), leaf_capacity=8, precisions=(0,), max_window=1, epsilon=1e-6)
    original = build_snapshot(records, config=config, layout=LayoutSpec(TreeSpec(0, 7,
        learned=True, precision=0, max_window=1)))
    changed = with_models(original, {})
    replay = dict(root=changed.layout.root.to_dict(), config=changed.config.to_dict(),
        models={"": changed.root.model.to_dict()})
    restored = replay_candidate(records, replay)
    assert candidate_identity(restored) == candidate_identity(changed)
    assert restored.config.max_window == 1
    assert restored.layout.root.max_window == 1
    assert restored.root.model.certify(restored.root.table)


def test_new_policy_keeps_compact_proof_records_and_bounded_snapshot_beam():
    records = Records(tuple(range(0, 48, 4)), key_width=6)
    snapshot, report = select(records)
    search = report["search"]
    assert search["resource_model"]["maximum_cached_fragments"] == 32
    assert search["resource_model"]["maximum_cached_frontier_rows"] == 50000
    assert search["retained_snapshots"] <= search["active_beam_limit"] + search["pending_lookahead_limit"]
    for stage in search["stage_registry"].values():
        assert "compiled_identity" in stage["plan"]
        assert "required_actions" not in stage["plan"]
    for row in search["proposals"]:
        if "replay" in row:
            assert candidate_identity(replay_candidate(records, row["replay"])) == row["canonical_layout_identifier"]
