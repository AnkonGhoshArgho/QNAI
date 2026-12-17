from bisect import bisect_left
from itertools import combinations_with_replacement, product

import pytest

from qnai.final_model import FinalSnapshot, owned_bounds
from qnli_v3.model import Records, build_snapshot


@pytest.mark.parametrize("guard", ["none", "extreme"])
def test_final_ownership_exhaustive(guard):
    for n in range(6):
        for keys in combinations_with_replacement(range(4), n):
            tree = build_snapshot(Records(keys, key_width=2, payload_width=0), fanout=3, leaf_capacity=2, learned=False)
            frozen = FinalSnapshot(tree, guard=guard)
            assert FinalSnapshot.from_dict(frozen.to_dict()).to_dict() == frozen.to_dict()
            for node in tree.nodes:
                bound = owned_bounds(node, tree.records, guard)
                if bound["active"]:
                    ranks = [bisect_left(node.table, t) for t in range(bound["domain"][0], bound["domain"][1]+1)]
                    assert (min(ranks), max(ranks)) == (bound["rank_low"], bound["rank_high"])
                    if bound["width"] == 1:
                        a = bound["rank_low"]
                        assert all(bisect_left(node.table,t) == a + int(node.table[a] < t) for t in range(bound["domain"][0],bound["domain"][1]+1))


def test_final_binary_search_invariant():
    for n in range(9):
        table = tuple(2*i for i in range(n))
        for low, high in combinations_with_replacement(range(n+1), 2):
            for t in range(2*n+2):
                truth = bisect_left(table,t)
                if not low <= truth <= high:
                    continue
                answer = 0
                for level in reversed(range((high-low).bit_length())):
                    index = low + (answer >> (level+1) << (level+1)) + (1 << level)-1
                    if index < high and index < n and table[index] < t:
                        answer |= 1 << level
                assert low+answer == truth
