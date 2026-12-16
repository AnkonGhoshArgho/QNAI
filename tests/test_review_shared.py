import bisect
import math

import pytest

from qnli_v3.circuits import build_point, build_rank, build_range
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.shared import shared_frontier_rank
from qnli_v3.validation import pack, permutation, sparse_evolve, state_error


def mixed_snapshot():
    keys = (0, 0, 1, 2, 3, 7, 8, 8, 13, 18, 19, 25, 26, 29, 31)
    config = BuilderConfig(fanouts=(3, 5), leaf_capacity=2, precisions=(0, 1, 7, 19))
    return build_snapshot(Records(keys, key_width=5), config=config)


def expected_path(snapshot, threshold):
    if threshold >= 1 << snapshot.records.key_width:
        return 0
    node, value, offset = snapshot.root, 0, 0
    for width in snapshot.path_widths:
        digit = sum(snapshot.records.keys[child.end - 1] < threshold for child in node.children[:-1]) if node.children else 0
        if node.children:
            node = node.children[digit]
        value |= digit << offset
        offset += width
    return value


def test_shared_mixed_precision_end_to_end_rank_and_inverse():
    snapshot = mixed_snapshot()
    assert len({node.model.f for _, node in snapshot.frontier(1)}) > 1
    assert any(node.model.B < 0 for node in snapshot.nodes)
    query = build_rank(snapshot, backend="shared")
    assert query.metadata["arithmetic_backend"] == "shared"
    assert all(stage["coherent_model_arithmetic_evaluations"] == 1 for stage in query.metadata["stages"])
    inverse = query.circuit.inverse()
    for threshold in range(64):
        source = pack(query.registers["threshold"], threshold)
        rank = bisect.bisect_left(snapshot.records.keys, threshold) if threshold <= 32 else 0
        expected = source | pack(query.registers["rank"], rank) | pack(query.registers["path"], expected_path(snapshot, threshold))
        actual = permutation(query.circuit, source)
        assert actual == expected, (threshold, actual ^ expected)
        assert permutation(inverse, actual) == source


def test_shared_frontier_invalid_descriptor_arbitrary_output_and_guard():
    snapshot = mixed_snapshot()
    depth = 1
    e = Emitter()
    threshold = e.alloc(5)
    prefix = e.alloc(sum(snapshot.path_widths[:depth]))
    output = e.alloc(snapshot.path_widths[depth])
    guard = e.alloc(1)[0]
    shared_frontier_rank(e, snapshot, depth, threshold, prefix, output, controls=[guard])
    rows = {digits[0]: node for digits, node in snapshot.frontier(depth)}
    cases = [(3, 0), (3, 31)]
    for address, node in rows.items():
        if node.owned[0] <= node.owned[1]:
            cases.extend((address, t) for t in node.owned)
    for address, t in cases:
        for initial in (0, (1 << len(output)) - 1):
            for selected in (0, 1):
                source = pack(threshold, t) | pack(prefix, address) | pack(output, initial) | (selected << guard)
                node = rows.get(address)
                local = bisect.bisect_left(node.table, t) if node is not None and selected else 0
                expected = source ^ pack(output, local)
                assert permutation(e.qc, source) == expected


@pytest.mark.parametrize("learned", [False, True])
def test_shared_maximum_keys_and_arbitrary_point_outputs(learned):
    records = Records((0, 0, 2, 7, 15), (0, 3, 1, 2, 1), 4, 2)
    snapshot = build_snapshot(records, fanout=3, leaf_capacity=2, precision=0, learned=learned)
    query = build_point(snapshot, backend="shared")
    for key in range(16):
        position = bisect.bisect_left(records.keys, key)
        answer = 0
        if position < records.n and records.keys[position] == key:
            answer = 1 | (position << 1) | (records.payloads[position] << (1 + records.q))
        for initial in (0, 37, (1 << len(query.registers["answer"])) - 1):
            source = pack(query.registers["query"], key) | pack(query.registers["answer"], initial)
            expected = pack(query.registers["query"], key) | pack(query.registers["answer"], initial ^ answer)
            assert permutation(query.circuit, source) == expected


def test_shared_64_bit_sentinel_and_invalid_inputs():
    maximum = (1 << 64) - 1
    snapshot = build_snapshot(Records((maximum, maximum), key_width=64), fanout=3, leaf_capacity=1, precision=0)
    query = build_rank(snapshot, backend="shared")
    for threshold in (0, maximum - 1, maximum, 1 << 64, (1 << 64) + 1, (1 << 65) - 1):
        source = pack(query.registers["threshold"], threshold)
        rank = 2 if threshold == 1 << 64 else 0
        expected = source | pack(query.registers["rank"], rank)
        assert permutation(query.circuit, source) == expected


def test_shared_range_duplicate_and_empty_coherent_branches():
    records = Records((1, 1, 3), (0, 1, 1), 2, 1)
    snapshot = build_snapshot(records, fanout=3, leaf_capacity=1, precision=0)
    query = build_range(snapshot, epsilon=0.2, backend="shared")
    initial, expected = {}, {}
    for lower, upper, amplitude in ((0, 3, 0.5), (1, 1, 0.5j), (2, 2, -0.5), (3, 0, -0.5j)):
        source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper)
        initial[source] = amplitude
        matches = [i for i, key in enumerate(records.keys) if lower <= key <= upper]
        if not matches:
            expected[source | pack(query.registers["empty"], 1)] = amplitude
        else:
            for index in matches:
                word = records.keys[index] | (records.payloads[index] << records.key_width)
                address = source | pack(query.registers["position"], index) | pack(query.registers["record"], word)
                expected[address] = amplitude / math.sqrt(len(matches))
    actual = sparse_evolve(query.circuit, initial, timeout=120)
    assert state_error(actual, expected) <= 0.2 + 1e-11
