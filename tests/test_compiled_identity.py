from collections import Counter
import random

import pytest

from qnai.counting import counting_backend, count_resources
from qnai.resource_bounds import ResourceModel, resource_certificate, stage_fragment, validate_actual
from qnai.resource_refinement import stage_plan
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import Records, BuilderConfig, TreeSpec, LayoutSpec, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.resources import native_compile
from qnli_v3.shared import shared_frontier_rank


def collision_pair(learned=False):
    def leaf(a, b):
        return TreeSpec(a, b, learned=learned)
    def internal(a, b, *children):
        return TreeSpec(a, b, tuple(children), learned=False)
    i0 = internal(0, 2, leaf(0, 1), leaf(1, 2))
    i1 = internal(2, 4, leaf(2, 3), leaf(3, 4))
    roots = (internal(0, 8, internal(0, 4, i0, i1), leaf(4, 5), leaf(5, 6), leaf(6, 8)),
             internal(0, 8, internal(0, 6, i0, i1, leaf(4, 5), leaf(5, 6)), leaf(6, 8)))
    records = Records(tuple(range(8)), key_width=4)
    config = BuilderConfig(fanouts=(4,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    return tuple(build_snapshot(records, config=config, layout=LayoutSpec(root, name=name))
                 for root, name in zip(roots, "AB"))


def complete_counts(snapshot):
    result = {}
    for name, build in (("point", build_point), ("range", build_range)):
        with counting_backend():
            query = build(snapshot)
        allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", 1e-6)
        result[name] = count_resources(query, epsilon=allowance, depth_work_limit=0)
    return result


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("learned", [False, True])
def test_width_permutation_collision_is_repaired_and_both_orders_reconcile(reverse, learned):
    a, b = collision_pair(learned)
    pa, pb = stage_plan(a, 2), stage_plan(b, 2)
    assert a.path_widths == (2, 1, 1)
    assert b.path_widths == (1, 2, 1)
    assert pa["prefix_width"] == pb["prefix_width"] == 3
    assert [r["node_id"] for r in pa["frontier"]] == [r["node_id"] for r in pb["frontier"]]
    assert [r["encoded_catalog_address"] for r in pa["frontier"]] == [0, 4]
    assert [r["encoded_catalog_address"] for r in pb["frontier"]] == [0, 2]
    assert pa["stage_id"] != pb["stage_id"]
    assert pa["catalogs"]["keys"]["table_id"] != pb["catalogs"]["keys"]["table_id"]
    assert stage_fragment(a, 2)["native_gates"] - stage_fragment(b, 2)["native_gates"] == 148
    model = ResourceModel(a.records, epsilon=1e-6)
    snapshots = (b, a) if reverse else (a, b)
    bounds, actuals = [], []
    for snapshot in snapshots:
        bounds.append(model.analyze(snapshot))
        actuals.append({"operations": complete_counts(snapshot)})
        validate_actual(bounds[-1], actuals[-1])
    assert model.misses == 8
    assert model.hits == 0
    misses = model.misses
    repeated = model.analyze(snapshots[0])
    assert repeated["certificate_id"] == bounds[0]["certificate_id"]
    assert model.misses == misses
    assert model.hits == 4
    certificate = resource_certificate(bounds[1], bounds[0], reference_id=snapshots[0].snapshot_hash)
    difference = sum(m["native_gates"] for m in actuals[0]["operations"].values()) - sum(
        m["native_gates"] for m in actuals[1]["operations"].values())
    assert certificate["savings"] == dict(lower=difference, upper=difference)


def test_collision_fragments_match_expanded_native_circuits():
    for snapshot in collision_pair():
        e = Emitter("independent_irregular_stage")
        threshold, prefix, result, control = e.alloc(4), e.alloc(3), e.alloc(1), e.alloc(1)
        shared_frontier_rank(e, snapshot, 2, threshold, prefix, result, controls=control)
        _, metrics = native_compile(e.qc, max_gates=None, max_logical_gates=None)
        expected = stage_fragment(snapshot, 2)
        assert metrics["native_gates"] == expected["native_gates"]
        assert Counter(metrics["compiled_operations"]) == Counter(expected["native_operations"])


def test_legacy_bound_artifact_cannot_be_promoted_to_a_new_certificate():
    legacy = dict(format="qnai.resource_bounds.v1", status="CERTIFIED_EXACT_GATE_LEDGER",
                  objective=dict(lower=1, upper=1), operations={})
    with pytest.raises(ValueError, match="schema"):
        resource_certificate(legacy, None, reference_id=None)
    with pytest.raises(ValueError, match="schema"):
        validate_actual(legacy, {"operations": {}})


def test_deterministic_irregular_trees_reuse_only_identical_compiled_inputs():
    rng = random.Random(8127)
    records = Records(tuple(i // 2 for i in range(13)), key_width=4)
    config = BuilderConfig(fanouts=(5,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    def tree(a, b, depth=0):
        if b - a < 2 or depth == 4 or rng.randrange(4) == 0:
            return TreeSpec(a, b, learned=bool(rng.randrange(2)))
        count = rng.randrange(2, min(5, b - a) + 1)
        edges = [a, *sorted(rng.sample(range(a + 1, b), count - 1)), b]
        return TreeSpec(a, b, tuple(tree(x, y, depth + 1) for x, y in zip(edges, edges[1:])),
                        learned=bool(rng.randrange(2)))
    model = ResourceModel(records, epsilon=1e-6)
    for i in range(16):
        snapshot = build_snapshot(records, config=config, layout=LayoutSpec(tree(0, records.n), name=str(i)))
        bounds = model.analyze(snapshot)
        validate_actual(bounds, {"operations": complete_counts(snapshot)})
        for depth in range(snapshot.height + 1):
            plan = stage_plan(snapshot, depth)
            assert model.fragments[plan["stage_id"]]["plan"]["compiled_identity"] == plan["compiled_identity"]
