import bisect
import itertools

import pytest

from qnli_v3.circuits import build_point, build_rank, build_range
from qnli_v3.model import Records, build_snapshot
from qnli_v3.validation import ideal_range, pack, permutation, sparse_evolve, state_error


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("memory", [
    dict(access="direct"),
    dict(access="tile", tile_core=1, compression="raw"),
    dict(access="tile", tile_core=2, compression="prefix"),
    dict(access="tile", tile_core=1, compression="delta"),
])
def test_rank_all_thresholds_and_inverse(learned, memory):
    cases = [[], [0], [3], [0, 0, 0, 0], [0, 0, 1, 2, 3], [0, 1, 1, 2, 2, 3, 3]]
    for keys in cases:
        snapshot = build_snapshot(Records(keys, key_width=2, payload_width=0), fanout=3,
                                  leaf_capacity=2, precision=2, learned=learned)
        query = build_rank(snapshot, **memory)
        inverse = query.circuit.inverse()
        for t in range(8):
            source = pack(query.registers["threshold"], t)
            actual = permutation(query.circuit, source)
            rank, path = snapshot.rank_with_path(t)
            path_value = sum(digit << sum(snapshot.path_widths[:d]) for d, digit in enumerate(path))
            expected = source | pack(query.registers["rank"], rank) | pack(query.registers["path"], path_value)
            assert actual == expected, (keys, learned, memory, t, actual ^ expected)
            assert permutation(inverse, actual) == source


def test_point_arbitrary_output_and_duplicates():
    snapshot = build_snapshot(Records([0, 0, 1, 3], [0, 2, 1, 3], 2, 2),
                              fanout=3, leaf_capacity=1, precision=2)
    query = build_point(snapshot)
    from qnli_v3.validation import point_answer
    for x, y in itertools.product(range(4), range(1 << len(query.registers["answer"]))):
        source = pack(query.registers["query"], x) | pack(query.registers["answer"], y)
        expected = pack(query.registers["query"], x) | pack(query.registers["answer"], y ^ point_answer(snapshot.records, x))
        assert permutation(query.circuit, source) == expected


@pytest.mark.parametrize("keys", [[], [0], [0, 0, 1], [0, 1, 2]])
def test_range_inclusive_cleanup(keys):
    snapshot = build_snapshot(Records(keys, key_width=2, payload_width=0), leaf_capacity=4, precision=2)
    query = build_range(snapshot, epsilon=0.1)
    for lower, upper in [(0, 0), (0, 1), (0, 3), (3, 3), (2, 1), (1, 2)]:
        source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper)
        actual = sparse_evolve(query.circuit, {source: 1}, timeout=60)
        assert state_error(actual, ideal_range(query, snapshot, lower, upper)) <= 0.1 + 1e-12
