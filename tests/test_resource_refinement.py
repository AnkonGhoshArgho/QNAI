from dataclasses import replace
import itertools

import pytest

from qnai.counting import counting_backend
from qnai.resource_bounds import stage_fragment
from qnai.resource_refinement import (blocker_indices, coordinated_proposals, stage_plan,
                                      stage_plans, width_blockers)
from qnli_v3.adaptive import AdaptivePolicy
from qnli_v3.circuits import build_rank
from qnli_v3.model import BuilderConfig, LayoutSpec, Records, TreeSpec, build_snapshot


def test_bucket_lemma_exhaustive_and_multiple_nonmaximal_blockers():
    for length in range(5):
        for values in itertools.product(range(9), repeat=length):
            rounds = max(values, default=0).bit_length()
            for target in range(5):
                blockers = blocker_indices(values, target)
                assert (rounds <= target) == (not blockers)
                assert all(values[i] >= 2 ** target for i in blockers)
                changed = [min(value, 2 ** target - 1) if i in blockers else value
                           for i, value in enumerate(values)]
                assert max(changed, default=0).bit_length() <= target
    assert blocker_indices([2, 3, 5, 7], 2) == (2, 3)
    assert blocker_indices([0, 1, 2, 3, 4, 7, 8], 0) == (1, 2, 3, 4, 5, 6)
    assert blocker_indices([], 0) == ()


@pytest.mark.parametrize("values,target", [([-1], 0), ([True], 1), ([1], -1), ([1], True)])
def test_invalid_bucket_arguments(values, target):
    with pytest.raises(ValueError):
        blocker_indices(values, target)


def varied_leaves():
    records = Records(tuple(range(17)), key_width=5)
    children = tuple(TreeSpec(a, b, learned=False) for a, b in ((0, 2), (2, 5), (5, 10), (10, 17)))
    layout = LayoutSpec(TreeSpec(0, 17, children=children, learned=False))
    return build_snapshot(records, layout=layout, config=BuilderConfig(
        fanouts=(4,), leaf_capacity=16, precisions=(0,), epsilon=1e-6))


def test_all_separator_blockers_include_every_member_in_top_bucket():
    snapshot = varied_leaves()
    plan = stage_plan(snapshot, snapshot.height)
    assert plan["separator_only"]
    assert [row["correction_bound"] for row in plan["frontier"]] == [2, 3, 5, 7]
    assert plan["binary_probe_rounds"] == 3
    assert {tuple(row["span"]) for row in plan["frontier"] if row["node_id"] in plan["blockers"]} == {(5, 10), (10, 17)}
    internal = stage_plan(snapshot, 0, 0)
    assert internal["frontier"][0]["kind"] == "internal"
    assert internal["blockers"] == [internal["frontier"][0]["node_id"]]


def test_terminal_migration_recomputes_frontier_and_actual_emitted_schedule():
    snapshot = varied_leaves()
    policy = AdaptivePolicy(fallback_fanout=4, fanout_choices=(4,), precision_choices=(0,))
    proposals = list(coordinated_proposals(snapshot, snapshot.layout.root, policy))
    root, source, details = next(row for row in proposals if row[1] == "refine_provable_repartition"
                                and row[2]["old_depth"] == 1 and row[2]["target_rounds"] == 2)
    changed = build_snapshot(snapshot.records, config=snapshot.config, layout=LayoutSpec(root))
    assert changed.height == snapshot.height + 1
    assert len(details["handled"]) == 2
    old = stage_plan(snapshot, 1)
    new = stage_plan(changed, changed.height)
    assert old["stage_id"] != new["stage_id"]
    assert new["binary_probe_rounds"] <= 2
    promoted = [row for row in new["frontier"] if len(row["node_prefix"]) < changed.height]
    assert promoted
    assert all(len(row["catalog_digits"]) == changed.height for row in promoted)
    for depth, plan in enumerate(stage_plans(changed)):
        fragment = stage_fragment(changed, depth)
        assert len(fragment["probes"]) == plan["binary_probe_rounds"]


def test_singleton_and_zero_round_diagnostics_do_not_use_negative_shifts():
    for keys in ((), (1,)):
        snapshot = build_snapshot(Records(keys, key_width=2), learned=False)
        plan = stage_plan(snapshot, 0)
        assert plan["binary_probe_rounds"] == len(keys)
        if keys:
            assert plan["required_actions"][0]["split"] == "UNSPLITTABLE_RECORD_SPAN"
        else:
            assert not plan["blockers"]


def test_unreachable_precision_outlier_is_not_the_numerator_width_blocker():
    records = Records((1, 1, 1, 1, 2, 8), key_width=4)
    root = TreeSpec(0, 6, learned=False, children=(
        TreeSpec(0, 2, learned=True, precision=0),
        TreeSpec(2, 4, learned=True, precision=64),
        TreeSpec(4, 6, learned=True, precision=0)))
    snapshot = build_snapshot(records, layout=LayoutSpec(root), config=BuilderConfig(
        fanouts=(3,), leaf_capacity=2, precisions=(0, 64), epsilon=1e-6))
    plan = stage_plan(snapshot, 1)
    unreachable = next(row for row in plan["frontier"] if not row["reachable"])
    assert unreachable["fractional_bits"] == 64
    assert unreachable["numerator_bound"] == 0
    group = width_blockers(plan, "numerator", plan["widths"]["numerator"] - 1)
    assert group["blockers"]
    assert unreachable["node_id"] not in group["blockers"]
    with counting_backend():
        query = build_rank(snapshot)
    actual = query.metadata["stages"][1]
    assert actual["common_fractional_precision"] == 64
    assert actual["signed_numerator_width"] == plan["widths"]["numerator"]


@pytest.mark.parametrize("fanout", [2, 3, 5])
def test_widths_and_bounds_match_actual_rank_emission(fanout):
    records = Records((0, 0, 1, 4, 7, 7, 14, 15), key_width=4)
    config = BuilderConfig(fanouts=(fanout,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    snapshot = build_snapshot(records, config=config)
    with counting_backend():
        query = build_rank(snapshot)
    for plan, actual in zip(stage_plans(snapshot), query.metadata["stages"]):
        assert actual["maximum_correction_keys"] == plan["maximum_correction_keys"]
        assert actual["descriptor_width"] == plan["widths"]["descriptor"]
        for dim, field in (("coefficient", "coefficient_width"), ("numerator", "signed_numerator_width"),
                           ("error", "signed_error_width")):
            assert actual[field] == plan["widths"][dim]
            group = width_blockers(plan, dim, max(0, plan["widths"][dim] - 1))
            assert set(group["blockers"]) <= {row["node_id"] for row in plan["frontier"]}


def test_stage_identity_changes_after_certified_model_change():
    snapshot = varied_leaves()
    before = stage_plan(snapshot, 0)
    root = replace(snapshot.layout.root, learned=True, precision=0)
    changed = build_snapshot(snapshot.records, config=snapshot.config, layout=LayoutSpec(root))
    assert stage_plan(changed, 0)["stage_id"] != before["stage_id"]
