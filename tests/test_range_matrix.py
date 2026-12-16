import cmath
import math

import pytest

from qnli_v3.circuits import build_range
from qnli_v3.model import LayoutSpec, Records, TreeSpec, build_snapshot
from qnli_v3.resources import native_compile
from qnli_v3.validation import ideal_range, pack, sparse_evolve, state_error


@pytest.mark.parametrize("traversal", ["path", "full_id", "level_id"])
@pytest.mark.parametrize("compression", ["raw", "prefix", "delta"])
def test_coherent_range_composes_mixed_nodes_tiles_traversal_and_preparation(traversal, compression):
    records = Records([0, 1, 1, 3], [1, 0, 2, 3], 2, 2)
    layout = LayoutSpec(TreeSpec(0, 4, (TreeSpec(0, 2, learned=True, precision=2),
                                     TreeSpec(2, 4, learned=False)), learned=True, precision=0))
    snapshot = build_snapshot(records, layout=layout)
    preparation = {"raw": "compact", "prefix": "recursive", "delta": "calibrated"}[compression]
    query = build_range(snapshot, epsilon=.2, access="tile", tile_core=1, compression=compression,
                        traversal=traversal, correction="binary" if traversal == "path" else "count",
                        lookup="select_swap", swap_size=2, preparation=preparation)
    reference = query.emitter.alloc_fresh(1)[0]
    initial, expected = {}, {}
    for index, (lower, upper) in enumerate(((0, 3), (1, 1), (3, 0))):
        amplitude = cmath.exp(.43j * index) / math.sqrt(3)
        source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper) | ((index % 2) << reference)
        initial[source] = amplitude
        for address, value in ideal_range(query, snapshot, lower, upper).items():
            expected[address | ((index % 2) << reference)] = value * amplitude
    actual = sparse_evolve(query.circuit, initial)
    bound = query.metadata["preparation"]["logical_state_error_bound"]
    assert state_error(actual, expected) <= bound + 5e-11
    if traversal == "level_id" and compression == "raw":
        native, metrics = native_compile(query.circuit,
            epsilon=query.metadata["preparation"]["native_synthesis_error_allowance"])
        actual_native = sparse_evolve(native, initial)
        assert state_error(actual_native, expected) <= bound + metrics["synthesis_operator_error_bound"] + 5e-10
