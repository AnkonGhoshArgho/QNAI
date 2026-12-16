import bisect
import json

import pytest

from qnli_v3.adaptive import AdaptivePolicy, generate_layouts, refine_layouts
from qnli_v3.circuits import build_point
from qnli_v3.model import BuilderConfig, LayoutSpec, Records, Snapshot, TreeSpec, build_snapshot, layout_has_models
from qnli_v3.resources import native_compile


def specs(root):
    yield root
    for child in root.children:
        yield from specs(child)


def topology(root):
    return root.start, root.end, tuple(topology(child) for child in root.children)


def test_data_dependent_partitions_and_mixed_local_fallback():
    policy = AdaptivePolicy(fanout_choices=(2, 3, 5), precision_choices=(0, 8), leaf_capacity=4, fallback_leaf_capacity=4, max_layouts=16, max_proposals=64)
    regular = generate_layouts(Records(tuple(range(50)), key_width=6), policy)
    irregular = generate_layouts(Records((0,) * 25 + (63,) * 25, key_width=6), policy)
    regular_trees = [layout.root for layout in regular if layout.name == "data_dependent_split_refit"]
    irregular_trees = [layout.root for layout in irregular if layout.name == "data_dependent_split_refit"]
    assert regular_trees and irregular_trees
    assert {topology(root) for root in regular_trees} != {topology(root) for root in irregular_trees}
    assert any({node.learned for node in specs(root)} == {True, False} for root in irregular_trees)
    kinds = {proposal["source"] for proposal in irregular.report["proposals"]}
    assert {"bottom_up_subtree_merge", "contiguous_region_growth", "fanout_or_split_refit", "local_model_choice"} <= kinds
    assert any(len(node.children) == 5 for root in irregular_trees for node in specs(root))


@pytest.mark.parametrize("keys", [(), (0,), (3,), (0, 0, 1, 3), (1, 1, 1, 1), (0, 1, 1, 2, 3, 3)])
def test_every_generated_layout_is_certified_and_exact(keys):
    records = Records(keys, key_width=2)
    policy = AdaptivePolicy(fanout_choices=(2, 3), precision_choices=(0, 5), leaf_capacity=2, fallback_leaf_capacity=2, max_layouts=12, max_proposals=48)
    generated = generate_layouts(records, policy)
    assert generated.layouts
    assert any(not layout_has_models(layout) for layout in generated)
    identities = set()
    for layout in generated:
        snapshot = build_snapshot(records, layout=layout, config=BuilderConfig(precisions=policy.precision_choices, max_window=policy.max_window))
        identities.add(json.dumps(layout.root.to_dict(), sort_keys=True))
        assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
        for threshold in range(8):
            assert snapshot.rank(threshold) == (bisect.bisect_left(keys, threshold) if threshold <= 4 else 0)
    assert len(identities) == len(generated.layouts)
    assert all("layout" in proposal and "status" in proposal for proposal in generated.report["proposals"])


def test_tight_window_uses_exact_local_fallback_without_truncation():
    records = Records((1,), key_width=2)
    generated = generate_layouts(records, AdaptivePolicy(precision_choices=(0,), max_window=1, max_layouts=8, max_proposals=24))
    assert generated.layouts
    assert any(proposal["status"] == "REJECTED_CERTIFICATE" for proposal in generated.report["proposals"])
    assert any(layout.root.learned is False for layout in generated)
    for layout in generated:
        snapshot = build_snapshot(records, layout=layout, config=BuilderConfig(max_window=1))
        for threshold in range(5):
            assert snapshot.rank(threshold) == bisect.bisect_left(records.keys, threshold)


@pytest.mark.parametrize("setting", [dict(max_layouts=1), dict(max_proposals=1), dict(max_model_fits=1)])
def test_construction_work_limits_are_explicit_and_preserve_fallback(setting):
    policy = AdaptivePolicy(leaf_capacity=1, fallback_leaf_capacity=1, **setting)
    result = generate_layouts(Records((0, 1, 2, 3), key_width=2), policy)
    assert result.layouts
    assert len(result.layouts) <= policy.max_layouts
    assert result.report["proposal_count"] <= policy.max_proposals
    assert result.report["model_fit_evaluations"] <= policy.max_model_fits
    assert result.report["stop_reason"] is not None
    assert not layout_has_models(result.layouts[0])


def test_actual_complete_circuit_cost_controls_local_precision_and_modes():
    records = Records((2, 5, 9, 10, 11, 12, 12, 13), key_width=4)
    initial = LayoutSpec(TreeSpec(0, records.n, learned=True, precision=8))
    policy = AdaptivePolicy(precision_choices=(0, 8), fanout_choices=(2, 3), max_layouts=10, max_proposals=40, max_evaluations=10, refinement_steps=1)
    observed = {}

    def actual_cost(layout):
        snapshot = build_snapshot(records, layout=layout)
        query = build_point(snapshot)
        native, metrics = native_compile(query.circuit)
        result = dict(status="CERTIFIED_FEASIBLE", objective_native_gates=metrics["native_gates"], peak_qubits=metrics["logical_qubits"], objective_depth=metrics["circuit_depth"], classical_storage_bytes=len(json.dumps(snapshot.to_dict())), canonical_layout_identifier=layout.fingerprint)
        observed[layout.fingerprint] = result
        return result

    result = refine_layouts(records, [initial], actual_cost, policy)
    assert result.selected is not None
    assert result.report["evaluation_count"] == len(observed)
    selected = observed[result.selected.fingerprint]
    assert selected["objective_native_gates"] == min(row["objective_native_gates"] for row in observed.values())
    choices = {(layout.root.learned, layout.root.precision) for layout in result.layouts}
    assert (False, None) in choices
    assert (True, 0) in choices
    assert any(proposal["source"] == "fanout_or_split_refit" for proposal in result.report["proposals"])
    assert result.report["selection_basis"].startswith("callback complete-circuit cost")


def test_all_local_operation_families_are_exposed_under_small_budget():
    root = TreeSpec(0, 6, (TreeSpec(0, 1, learned=False), TreeSpec(1, 4, learned=False), TreeSpec(4, 6, learned=False)), learned=False)
    policy = AdaptivePolicy(precision_choices=(0,), fanout_choices=(2,), max_layouts=8, max_proposals=24, max_evaluations=8, refinement_steps=1)
    result = refine_layouts(Records((0, 1, 2, 3, 4, 7), key_width=3), [LayoutSpec(root)], lambda layout: (100, 100), policy)
    kinds = {proposal["source"] for proposal in result.report["proposals"]}
    assert {"local_model_choice", "bottom_up_subtree_merge", "contiguous_region_growth", "fanout_or_split_refit"} <= kinds


def test_refinement_global_budget_and_invalid_callback_are_explicit():
    records = Records((0, 1), key_width=1)
    layout = LayoutSpec(TreeSpec(0, 2, learned=False))
    result = refine_layouts(records, [layout], lambda layout: {"status": "REJECTED", "reason": "GLOBAL_CANDIDATE_EVALUATION_BUDGET"})
    assert result.selected is None
    assert result.report["evaluation_count"] == 1
    assert result.report["stop_reason"] == "GLOBAL_CANDIDATE_EVALUATION_BUDGET"
    with pytest.raises(ValueError, match="finite nonnegative"):
        refine_layouts(records, [layout], lambda layout: (float("nan"),))


def test_64_bit_candidate_generation_and_policy_roundtrip():
    maximum = (1 << 64) - 1
    records = Records((0, (1 << 53) + 1, maximum - 1, maximum), key_width=64)
    policy = AdaptivePolicy(fanout_choices=(2, 3), precision_choices=(0, 17, 80), leaf_capacity=2, max_layouts=6, max_proposals=20)
    assert AdaptivePolicy.from_dict(policy.to_dict()) == policy
    generated = generate_layouts(records, policy)
    assert generated.layouts
    for layout in generated:
        snapshot = build_snapshot(records, layout=layout)
        for threshold in (0, 1, 1 << 53, (1 << 53) + 1, (1 << 53) + 2, maximum - 1, maximum, 1 << 64, (1 << 65) - 1):
            assert snapshot.rank(threshold) == (bisect.bisect_left(records.keys, threshold) if threshold <= 1 << 64 else 0)


@pytest.mark.parametrize("parameters", [dict(fanout_choices=(1,)), dict(precision_choices=(-1,)), dict(max_window=0), dict(max_depth=-1), dict(max_layouts=0), dict(max_model_fits=0), dict(refinement_steps=-1)])
def test_reject_invalid_adaptive_policy(parameters):
    with pytest.raises(ValueError):
        AdaptivePolicy(**parameters)
