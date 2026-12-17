import json

import pytest

from qnai import adaptive_build
from qnai.crossover import make_workload
from qnli_v3.memory import PreparedQROM
from qnli_v3.model import Records


@pytest.mark.parametrize("width,words", [(0, {0: 3}), (3, {}), (3, {0: 0, 1: 5, 4: 3, 7: 6}), (4, {2: 1, 3: 2, 10: 7})])
@pytest.mark.parametrize("partition", [1, 2, 4])
def test_cached_decoder_matches_independent_explicit_trie(width, words, partition):
    partition = min(partition, 1 << width)
    prepared = PreparedQROM(words)
    actual = prepared.metadata(width, 3, partition, "direct" if partition == 1 else "select_swap")
    selected = dict(words)
    if partition > 1:
        selected = {}
        for index, value in words.items():
            bank, slot = divmod(index, partition)
            selected[bank] = selected.get(bank, 0) | (value << (3 * slot))
    depth = width - (partition.bit_length() - 1)
    edges = {(level, address >> (depth - level)) for address, value in selected.items() if value for level in range(1, depth + 1)}
    factor = 1 if partition == 1 else 2
    assert actual["decoder_edges"] == factor * len(edges)
    assert actual["selector_x"] == factor * 4 * sum(not (prefix & 1) for _, prefix in edges)
    assert actual["selector_cx"] == factor * 2 * sum(level == 1 for level, _ in edges) + 4 * (partition - 1) * 3
    assert actual["selector_ccx"] == factor * 2 * sum(level > 1 for level, _ in edges) + 2 * (partition - 1) * 3
    assert actual == prepared.metadata(width, 3, partition, actual["lookup"])


def test_prepared_table_cannot_be_invalidated_by_mutable_source():
    original = {0: 3, 2: 7}
    prepared = PreparedQROM(original)
    expected = prepared.metadata(2, 3, 1, "direct")
    original[0] = 0
    assert prepared[0] == 3
    with pytest.raises(TypeError):
        prepared[0] = 1
    with pytest.raises(AttributeError):
        prepared.nonzero = ()
    expected["decoder_edges"] = -1
    assert prepared.metadata(2, 3, 1, "direct")["decoder_edges"] >= 0
    with pytest.raises(ValueError):
        prepared.validate(1, 3)
    with pytest.raises(ValueError):
        prepared.validate(2, 2)


def settings(tmp_path):
    records = Records((0, 2, 3, 7), key_width=3)
    return records, dict(fanout=2, leaf_capacity=2, precision=0, epsilon=1e-6,
        candidate_limit=1, model_fit_limit=1, refinement_steps=0, max_qubits=10000,
        max_native_gates=0, workload=make_workload(records, 8, 43), checkpoint_dir=tmp_path)


def test_completed_operations_resume_without_recounting(tmp_path, monkeypatch):
    records, args = settings(tmp_path)
    first, before = adaptive_build.select_snapshot(records, **args)
    def fail(*args, **kwargs):
        raise AssertionError("A completed operation was recounted")
    monkeypatch.setattr(adaptive_build, "count_resources", fail)
    second, after = adaptive_build.select_snapshot(records, **args)
    assert before["selected_layout"] == after["selected_layout"]
    assert before["candidates"] == after["candidates"]
    assert first.snapshot_hash == second.snapshot_hash
    assert all(p["cache_source"] == "candidate_checkpoint" for p in after["selected_profiles"].values())


def test_interruption_after_point_keeps_partial_candidate(tmp_path, monkeypatch):
    records, args = settings(tmp_path)
    events = []
    def stop(details):
        events.append(details)
        if details["stage"] == "saved_point":
            raise RuntimeError("deliberate interruption")
    with pytest.raises(RuntimeError, match="deliberate"):
        adaptive_build.select_snapshot(records, **args, progress=stop)
    assert len(list(tmp_path.glob('*/point.json'))) == 1
    assert not list(tmp_path.glob('*/range.json'))
    calls = []
    original = adaptive_build.count_resources
    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(adaptive_build, "count_resources", count)
    adaptive_build.select_snapshot(records, **args)
    assert len(calls) == 1


def test_checkpoint_rejects_changed_workload_and_corruption(tmp_path):
    records, args = settings(tmp_path)
    adaptive_build.select_snapshot(records, **args)
    with pytest.raises(ValueError, match="checkpoint"):
        adaptive_build.select_snapshot(records, **dict(args, workload=make_workload(records, 9, 44)))
    path = next(tmp_path.glob('*/point.json'))
    value = json.loads(path.read_text())
    value["profile"]["metrics"]["native_gates"] += 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checkpoint"):
        adaptive_build.select_snapshot(records, **args)


def test_refinement_reuses_certified_seed_snapshots(monkeypatch):
    import qnli_v3.adaptive as module
    from qnai.crossover import fingerprint
    records = Records((0, 1, 2, 4, 7), key_width=3)
    policy = module.AdaptivePolicy(fanout_choices=(2,), precision_choices=(0,), leaf_capacity=2,
        fallback_leaf_capacity=2, max_layouts=3, max_model_fits=1000, refinement_steps=0)
    certified = {}
    def accept(layout, snapshot):
        certified[fingerprint(layout.root.to_dict())] = dict(height=snapshot.height,
            path_bits=snapshot.path_bits, node_count=len(snapshot.nodes),
            learned_nodes=sum(node.model is not None for node in snapshot.nodes),
            maximum_window=max((node.max_window for node in snapshot.nodes if node.model is not None), default=0))
    generated = module.generate_layouts(records, policy, on_certified=accept)
    def fail(*args, **kwargs):
        raise AssertionError("A certified seed was rebuilt")
    monkeypatch.setattr(module, "build_snapshot", fail)
    result = module.refine_layouts(records, generated.layouts, lambda layout: (10, 20), policy,
                                  certified_layouts=certified)
    assert result.selected is not None
    assert result.report["evaluation_count"] == len(generated.layouts)
