import bisect
import itertools

import pytest

from qnli_v3.model import BuilderConfig, Records, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.shared import shared_frontier_rank
from qnli_v3.validation import pack, permutation


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("keys", [[], [0], [0, 0, 1, 2, 3], [0, 1, 1, 2, 2, 3, 3]])
def test_shared_frontier_clean_xor_and_invalid_prefixes(learned, keys):
    snapshot = build_snapshot(Records(keys, key_width=2, payload_width=0),
                              fanout=3, leaf_capacity=2, precision=2, learned=learned)
    for depth in range(snapshot.height + 1):
        e = Emitter()
        threshold = e.alloc(2)
        prefix = e.alloc(sum(snapshot.path_widths[:depth]))
        result = e.alloc(snapshot.records.q if depth == snapshot.height else snapshot.path_widths[depth])
        guard = e.alloc(1)[0]
        shared_frontier_rank(e, snapshot, depth, threshold, prefix, result, controls=[guard])
        frontiers = {}
        for digits, node in snapshot.frontier(depth):
            encoded = sum(digit << sum(snapshot.path_widths[:i]) for i, digit in enumerate(digits))
            frontiers[encoded] = node
        outputs = [0, (1 << len(result)) - 1]
        for t, path, output, selected in itertools.product(range(4), range(1 << len(prefix)), outputs, [0, 1]):
            node = frontiers.get(path)
            if node is None or (depth < snapshot.height and node.is_leaf):
                expected = 0
            elif node.owned[0] <= t <= node.owned[1]:
                expected = bisect.bisect_left(node.table, t)
                if depth == snapshot.height:
                    expected += node.start
            else:
                continue
            source = pack(threshold, t) | pack(prefix, path) | pack(result, output) | (selected << guard)
            wanted = source ^ pack(result, expected if selected else 0)
            assert permutation(e.qc, source) == wanted, (keys, learned, depth, t, path, output, selected)


@pytest.mark.parametrize("keys", [[0, 0, 0, 1, 2, 3], [0, 1, 4, 5, 9, 15]])
def test_shared_mixed_precision_and_signed_coefficients(keys):
    snapshot = build_snapshot(Records(keys, key_width=4),
                              config=BuilderConfig(fanouts=(3,), leaf_capacity=2, precisions=(0, 1, 3, 5)))
    depth = snapshot.height
    e = Emitter()
    threshold = e.alloc(4)
    prefix = e.alloc(sum(snapshot.path_widths[:depth]))
    output = e.alloc(snapshot.records.q)
    metadata = shared_frontier_rank(e, snapshot, depth, threshold, prefix, output)
    assert metadata["common_fractional_precision"] == max(node.model.f for _, node in snapshot.frontier(depth))
    for digits, node in snapshot.frontier(depth):
        encoded = sum(digit << sum(snapshot.path_widths[:i]) for i, digit in enumerate(digits))
        for value in range(node.owned[0], node.owned[1] + 1):
            expected = node.start + bisect.bisect_left(node.table, value)
            source = pack(threshold, value) | pack(prefix, encoded)
            assert permutation(e.qc, source) == source | pack(output, expected)
