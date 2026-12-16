import bisect
import copy
import hashlib
import itertools
import json

import pytest

from qnli_v3.model import BuilderConfig, LayoutSpec, Predictor, Records, Snapshot, TreeSpec, build_snapshot, layout_from_snapshot, layout_has_models


def rehash(value):
    payload = {key: item for key, item in value.items() if key != "snapshot_hash"}
    value["snapshot_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return value


def test_arbitrary_contiguous_topology_mixed_modes_and_precision_roundtrip():
    records = Records((0, 1, 1, 3, 4, 5, 5, 7), tuple(range(8)), 3, 3)
    tree = TreeSpec(0, 8, (
        TreeSpec(0, 1, learned=False),
        TreeSpec(1, 5, (TreeSpec(1, 3, learned=True, precision=0), TreeSpec(3, 4, learned=False), TreeSpec(4, 5, learned=True, precision=19)), learned=True, precision=7),
        TreeSpec(5, 8, (TreeSpec(5, 6, learned=False), TreeSpec(6, 8, learned=True, precision=1)), learned=False),
    ), learned=True, precision=13)
    layout = LayoutSpec(tree, policy={"caller": "arbitrary contiguous spans"})
    snapshot = build_snapshot(records, layout=layout, config=BuilderConfig(precisions=(0,), precision_policy="fixed"))
    assert snapshot.height == 2
    assert {len(node.children) for node in snapshot.nodes if node.children} == {2, 3}
    assert {node.model.f for node in snapshot.nodes if node.model is not None} == {0, 1, 7, 13, 19}
    assert snapshot.to_dict()["format"] == "qnli_v3.snapshot.v2"
    assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
    assert LayoutSpec.from_dict(layout.to_dict()) == layout
    assert layout_has_models(layout)
    for threshold in range(16):
        expected = bisect.bisect_left(records.keys, threshold) if threshold <= 8 else 0
        assert snapshot.rank(threshold) == expected


def test_tiny_all_families_with_supplied_irregular_splits():
    for size in range(1, 6):
        for keys in itertools.combinations_with_replacement(range(4), size):
            children = tuple(TreeSpec(index, index + 1, learned=index % 2 == 0, precision=index % 3) for index in range(size))
            root = TreeSpec(0, size, children if size > 1 else (), learned=True, precision=5)
            snapshot = build_snapshot(Records(keys, key_width=2), layout=LayoutSpec(root))
            for threshold in range(8):
                assert snapshot.rank(threshold) == (bisect.bisect_left(keys, threshold) if threshold <= 4 else 0)
            assert Snapshot.from_dict(snapshot.to_dict()).snapshot_hash == snapshot.snapshot_hash


def test_duplicate_unreachable_span_stays_stored_and_correct():
    records = Records((1,) * 4, (0, 1, 2, 3), 2, 2)
    root = TreeSpec(0, 4, (TreeSpec(0, 1, learned=False), TreeSpec(1, 3, learned=True, precision=31), TreeSpec(3, 4, learned=True, precision=0)), learned=False)
    snapshot = build_snapshot(records, layout=LayoutSpec(root))
    assert snapshot.nodes[2].owned[0] > snapshot.nodes[2].owned[1]
    assert sum(node.size for node in snapshot.nodes if node.is_leaf) == 4
    for threshold in range(5):
        assert snapshot.rank(threshold) == bisect.bisect_left(records.keys, threshold)
    assert Snapshot.from_dict(snapshot.to_dict()) == snapshot


def test_frozen_snapshot_validates_actual_model_without_refitting():
    snapshot = build_snapshot(Records((1, 3), key_width=2), layout=LayoutSpec(TreeSpec(0, 2, learned=True, precision=0)), precision_policy="fixed")
    frozen = snapshot.to_dict()
    replacement = Predictor(0, 0, 0, 0, 1, 2, (0, 3))
    assert replacement.certify((1, 3))
    frozen["root"]["model"] = replacement.to_dict()
    restored = Snapshot.from_dict(rehash(frozen))
    assert restored.root.model == replacement
    assert restored.to_dict() == frozen


def test_invalid_frozen_spans_tables_and_models_rejected_even_with_new_hash():
    snapshot = build_snapshot(Records((0, 1, 2, 3), key_width=2), layout=LayoutSpec(TreeSpec(0, 4, (TreeSpec(0, 1, learned=False), TreeSpec(1, 4, learned=True, precision=3)), learned=True, precision=1)))
    for mutate in (
        lambda value: value["root"]["children"][0].update(end=2),
        lambda value: value["root"]["children"][1].update(prefix=[0]),
        lambda value: value["root"].update(table=[3]),
        lambda value: value["root"]["model"].update(e_high=10),
        lambda value: value.update(path_widths=[3]),
    ):
        damaged = copy.deepcopy(snapshot.to_dict())
        mutate(damaged)
        with pytest.raises(ValueError, match="validation failed"):
            Snapshot.from_dict(rehash(damaged))


def test_local_exact_fallback_preserves_global_window_policy():
    records = Records((1, 3), key_width=2)
    config = BuilderConfig(max_window=1, precisions=(0,))
    with pytest.raises(ValueError, match="not truncated"):
        build_snapshot(records, layout=LayoutSpec(TreeSpec(0, 2, learned=True, precision=0)), config=config)
    exact = build_snapshot(records, layout=LayoutSpec(TreeSpec(0, 2, learned=False)), config=config)
    assert exact.root.model is None
    assert Snapshot.from_dict(exact.to_dict()) == exact
    with pytest.raises(ValueError, match="not truncated"):
        build_snapshot(records, layout=LayoutSpec(TreeSpec(0, 2, learned=False, max_window=1)), config=config)


def test_64_bit_frozen_custom_layout_and_legacy_hash_compatibility():
    maximum = (1 << 64) - 1
    records = Records((0, (1 << 53) + 1, maximum, maximum), key_width=64)
    layout = LayoutSpec(TreeSpec(0, 4, (TreeSpec(0, 1, learned=False), TreeSpec(1, 4, learned=True, precision=80)), learned=True, precision=31))
    snapshot = build_snapshot(records, layout=layout)
    assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
    for threshold in (0, 1, 1 << 53, (1 << 53) + 1, (1 << 53) + 2, maximum, 1 << 64, (1 << 65) - 1):
        assert snapshot.rank(threshold) == (bisect.bisect_left(records.keys, threshold) if threshold <= 1 << 64 else 0)
    legacy = build_snapshot(records, fanout=3, leaf_capacity=1, precision=13)
    assert legacy.to_dict()["format"] == "qnli_v3.snapshot.v1"
    assert "adaptive_policy" not in legacy.to_dict()["config"]
    assert Snapshot.from_dict(legacy.to_dict()).to_dict() == legacy.to_dict()


def test_layout_immutability_window_template_and_timing_sink():
    policy = {"nested": [1, 2]}
    layout = LayoutSpec(TreeSpec(0, 1, learned=False, max_window=2), policy=policy)
    policy["nested"].append(3)
    layout.policy["nested"].append(4)
    assert layout.policy == {"nested": [1, 2]}
    profile = {}
    snapshot = build_snapshot(Records((0,), key_width=1), layout=layout, timing_sink=profile)
    assert layout_from_snapshot(snapshot).root.max_window == 2
    assert set(profile) == {"topology_seconds", "fitting_seconds", "certification_seconds", "total_seconds"}
    assert all(value >= 0 for value in profile.values())
    assert abs(profile["topology_seconds"] + profile["fitting_seconds"] + profile["certification_seconds"] - profile["total_seconds"]) < 1e-9
    assert "timing" not in json.dumps(snapshot.to_dict())


@pytest.mark.parametrize("root", [lambda: TreeSpec(0, 3, (TreeSpec(0, 1), TreeSpec(2, 3))), lambda: TreeSpec(0, 3, (TreeSpec(0, 2), TreeSpec(1, 3))), lambda: TreeSpec(0, 2, (TreeSpec(0, 2),)), lambda: TreeSpec(0, 2, (TreeSpec(0, 0), TreeSpec(0, 2)))])
def test_reject_invalid_caller_topology(root):
    with pytest.raises(ValueError):
        root()
