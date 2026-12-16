import bisect
import cmath
import itertools
import math
import random

import pytest

from qnli_v3.circuits import build_point, build_rank, build_range
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from qnli_v3.validation import pack, permutation, sparse_evolve, state_error


def reference_path(snapshot, threshold):
    if threshold >= 1 << snapshot.records.key_width:
        return 0
    node = snapshot.root
    value = 0
    offset = 0
    for width in snapshot.path_widths:
        if node.children:
            separators = [snapshot.records.keys[child.end - 1] for child in node.children[:-1]]
            digit = sum(separator < threshold for separator in separators)
            node = node.children[digit]
        else:
            digit = 0
        value |= digit << offset
        offset += width
    return value


def assert_rank(snapshot, query, threshold):
    source = pack(query.registers["threshold"], threshold)
    rank = bisect.bisect_left(snapshot.records.keys, threshold) if threshold <= 1 << snapshot.records.key_width else 0
    expected = source | pack(query.registers["rank"], rank) | pack(query.registers["path"], reference_path(snapshot, threshold))
    actual = permutation(query.circuit, source)
    assert actual == expected, (snapshot.records.keys, threshold, actual ^ expected)
    assert permutation(query.circuit.inverse(), actual) == source


@pytest.mark.parametrize("memory", [dict(access="direct"), dict(access="tile", tile_core=1, compression="raw"), dict(access="tile", tile_core=3, compression="prefix"), dict(access="tile", tile_core=2, compression="delta")])
def test_reviewer_randomized_rank_and_private_cleanup(memory):
    generator = random.Random(940237)
    fixtures = [(0,) * 9, (1, 1, 1, 1, 1, 12, 12, 31), tuple(range(13))]
    fixtures.extend(tuple(sorted(generator.randrange(32) for _ in range(generator.randrange(2, 15)))) for _ in range(3))
    for index, keys in enumerate(fixtures):
        config = BuilderConfig(fanouts=(3, 5), leaf_capacity=(1, 3, 7)[index % 3], precisions=((0,), (3,), (11,))[index % 3])
        snapshot = build_snapshot(Records(keys, key_width=5), learned=index % 2 == 0, config=config)
        query = build_rank(snapshot, **memory)
        thresholds = set(range(0, 64, 3)) | {0, 31, 32, 33, 63}
        thresholds.update(value for key in keys for value in (key, key + 1))
        for threshold in thresholds:
            assert_rank(snapshot, query, threshold)


def test_reviewer_64_bit_circuit_boundaries_and_point_outputs():
    maximum = (1 << 64) - 1
    for keys in ((maximum,), (0,)):
        snapshot = build_snapshot(Records(keys, (5,), 64, 3), leaf_capacity=1, precision=0)
        rank = build_rank(snapshot)
        for threshold in (0, 1, maximum, 1 << 64, (1 << 64) + 1, (1 << 65) - 1):
            assert_rank(snapshot, rank, threshold)
        point = build_point(snapshot)
        for key in (0, 1, maximum):
            expected_answer = (1 | (5 << (1 + snapshot.records.q))) if key == keys[0] else 0
            for initial in (0, 1, (1 << len(point.registers["answer"])) - 1):
                source = pack(point.registers["query"], key) | pack(point.registers["answer"], initial)
                expected = pack(point.registers["query"], key) | pack(point.registers["answer"], initial ^ expected_answer)
                assert permutation(point.circuit, source) == expected


def test_reviewer_mixed_range_superposition_preserves_relative_phases():
    records = Records((0, 0, 2, 5, 7), (1, 3, 2, 0, 1), 3, 2)
    snapshot = build_snapshot(records, fanout=3, leaf_capacity=1, precision=0)
    query = build_range(snapshot, epsilon=0.1, access="tile", tile_core=1, compression="delta")
    retained = set(query.metadata["retained_preparation_controls"])
    last_lift = max(index for index, item in enumerate(query.circuit.data) if item.operation.name == "h" and any(query.circuit.find_bit(bit).index in retained for bit in item.qubits))
    assert all(not retained.intersection(query.circuit.find_bit(bit).index for bit in item.qubits) for item in query.circuit.data[last_lift + 1:])
    reference_bit = query.circuit.num_qubits
    initial, expected = {}, {}
    for branch, (lower, upper) in enumerate(((0, 7), (0, 0), (4, 4), (7, 0))):
        base = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper)
        base |= (branch % 2) << reference_bit
        amplitude = cmath.exp(0.5j * math.pi * branch) / 2
        initial[base] = amplitude
        matching = [index for index, key in enumerate(records.keys) if lower <= key <= upper]
        if not matching:
            expected[base | pack(query.registers["empty"], 1)] = amplitude
        else:
            for position in matching:
                word = records.keys[position] | (records.payloads[position] << records.key_width)
                target = base | pack(query.registers["position"], position) | pack(query.registers["record"], word)
                expected[target] = amplitude / math.sqrt(len(matching))
    actual = sparse_evolve(query.circuit, initial, timeout=120)
    assert state_error(actual, expected) <= 0.1 + 1e-11
    assert abs(sum(abs(amplitude) ** 2 for amplitude in actual.values()) - 1) < 1e-10


def test_reviewer_point_output_mutation_is_detected():
    records = Records((0, 0, 2, 7), (0, 3, 2, 1), 3, 2)
    snapshot = build_snapshot(records, fanout=3, leaf_capacity=1, precision=0)
    query = build_point(snapshot)
    damaged = query.circuit.copy()
    answer_found = query.registers["answer"][0]
    for index, item in enumerate(damaged.data):
        if item.operation.name == "cx" and damaged.find_bit(item.qubits[-1]).index == answer_found:
            del damaged.data[index]
            break
    else:
        raise AssertionError("No found-output gate was available for the deliberate fault")
    source = pack(query.registers["query"], 0)
    expected = source | pack(query.registers["answer"], 1)
    assert permutation(query.circuit, source) == expected
    assert permutation(damaged, source) != expected
