import bisect
import itertools

import pytest

from qnli_v3.circuits import build_point, build_rank
from qnli_v3.memory import analyze_layout, load_qrom, tile_candidates
from qnli_v3.model import Records, LayoutSpec, TreeSpec, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.resources import native_compile
from qnli_v3.traversal import history_widths
from qnli_v3.validation import pack, unpack, permutation, point_answer, sparse_evolve, state_error


@pytest.mark.parametrize("traversal", ["path", "full_id", "level_id"])
@pytest.mark.parametrize("compression", ["raw", "prefix", "delta"])
@pytest.mark.parametrize("correction", ["binary", "count"])
def test_shared_tile_traversal_all_thresholds_and_inverse(traversal, compression, correction):
    keys = [0, 0, 1, 2, 3]
    snapshot = build_snapshot(Records(keys, key_width=2), fanout=3, leaf_capacity=2, precision=2)
    query = build_rank(snapshot, access="tile", tile_core=1, compression=compression,
                       correction=correction, traversal=traversal,
                       lookup="select_swap", swap_size=2)
    for threshold in range(8):
        source = pack(query.registers["threshold"], threshold)
        actual = permutation(query.circuit, source)
        wanted = bisect.bisect_left(keys, threshold) if threshold < 4 else len(keys) if threshold == 4 else 0
        assert unpack(actual, query.registers["rank"]) == wanted
        assert not any(actual >> bit & 1 for bit in query.private)
        assert permutation(query.circuit.inverse(), actual) == source
        if threshold >= 4:
            assert unpack(actual, query.registers["path"]) == 0
    assert len(query.registers["path"]) == sum(history_widths(snapshot, traversal))
    assert query.metadata["arithmetic_backend"] == "shared"
    layout = analyze_layout(snapshot, dict(access="tile", tile_core=1, compression=compression,
                                          correction=correction, traversal=traversal,
                                          lookup="select_swap", swap_size=2), query=query)
    assert layout["classical_storage"]["total_bytes"] > 0
    assert layout["qrom_invocations"] > 0
    assert layout["tile_padding_slots"] >= 0
    assert layout["tile_duplicated_key_slots"] >= 0
    assert layout["storage_status"] == "ACTUAL_MATERIALIZED_CATALOGS"


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("traversal", ["path", "full_id", "level_id"])
def test_point_arbitrary_outputs_under_reference_traversals(learned, traversal):
    snapshot = build_snapshot(Records([0, 0, 1, 3], [1, 2, 3, 0], key_width=2, payload_width=2),
                              fanout=3, leaf_capacity=2, precision=2, learned=learned)
    query = build_point(snapshot, access="tile", tile_core=2, compression="delta",
                        correction="binary", traversal=traversal)
    for key, initial in itertools.product(range(4), [0, (1 << len(query.registers["answer"])) - 1]):
        source = pack(query.registers["query"], key) | pack(query.registers["answer"], initial)
        expected = source ^ pack(query.registers["answer"], point_answer(snapshot.records, key))
        assert permutation(query.circuit, source) == expected


def test_select_swap_arbitrary_targets_entanglement_and_native_phase():
    emitter = Emitter()
    reference, address, output = emitter.alloc(1)[0], emitter.alloc(2), emitter.alloc(2)
    emitter.lookup, emitter.swap_size = "select_swap", 2
    rows = {0: 1, 1: 2, 3: 3}
    load_qrom(emitter, address, output, rows)
    initial = {pack(address, key) | pack(output, word) | ((key & 1) << reference):
               (1j ** key) * ((-1) ** word) / 4 for key, word in itertools.product(range(4), range(4))}
    expected = {state ^ pack(output, rows.get(unpack(state, address), 0)): amplitude
                for state, amplitude in initial.items()}
    actual = sparse_evolve(emitter.qc, initial)
    assert state_error(actual, expected) < 1e-12
    native, metrics = native_compile(emitter.qc)
    assert state_error(sparse_evolve(native, initial), expected) < 1e-11
    assert metrics["synthesis_operator_error_bound"] == 0


def test_data_and_budget_derived_tile_candidates_and_compression_validation():
    snapshot = build_snapshot(Records([0, 1, 3, 7, 15], key_width=4), fanout=3, leaf_capacity=3)
    proposals = tile_candidates(snapshot, max_qubits=128, max_candidates=7)
    assert 1 in proposals and 1 <= len(proposals) <= 7
    assert proposals == sorted(set(proposals))
    with pytest.raises(ValueError, match="compression requires tiled"):
        build_rank(snapshot, access="direct", compression="delta")


def test_mixed_adaptive_fanouts_precisions_early_leaf_and_local_separator():
    keys = [0, 0, 1, 2, 3, 3]
    layout = LayoutSpec(TreeSpec(0, 6, (
        TreeSpec(0, 1, learned=False),
        TreeSpec(1, 6, (TreeSpec(1, 3, learned=True, precision=0),
                        TreeSpec(3, 4, learned=False),
                        TreeSpec(4, 6, learned=True, precision=5)), learned=True, precision=2),
    ), learned=False))
    snapshot = build_snapshot(Records(keys, key_width=2), layout=layout)
    for traversal, compression, correction in itertools.product(
            ("path", "full_id", "level_id"), ("raw", "prefix", "delta"), ("binary", "count")):
        query = build_rank(snapshot, access="tile", tile_core=2, compression=compression,
                           traversal=traversal, correction=correction)
        for threshold in range(8):
            source = pack(query.registers["threshold"], threshold)
            actual = permutation(query.circuit, source)
            wanted = bisect.bisect_left(keys, threshold) if threshold < 4 else len(keys) if threshold == 4 else 0
            assert unpack(actual, query.registers["rank"]) == wanted
            assert not any(actual >> bit & 1 for bit in query.private)
            assert permutation(query.circuit.inverse(), actual) == source


def test_system_storage_unions_point_and_range_catalogs():
    from copy import deepcopy
    from qnli_v3.circuits import build_range
    from qnli_v3.memory import aggregate_storage
    snapshot = build_snapshot(Records([0, 1, 1, 1], key_width=1), fanout=2,
                              leaf_capacity=2, learned=False)
    layouts = [analyze_layout(snapshot, query=build_point(snapshot)),
               analyze_layout(snapshot, query=build_range(snapshot, preparation="calibrated", epsilon=.1))]
    assert [layout["classical_storage"]["total_bytes"] for layout in layouts] == [7, 8]
    storage = aggregate_storage(layouts)
    assert storage["total_bytes"] == 9
    assert storage["record_catalog_bytes"] == 3
    assert aggregate_storage(layouts + layouts) == storage
    assert aggregate_storage(reversed(layouts)) == storage
    malformed = deepcopy(layouts[0])
    malformed["tables"][0]["physical_stored_bits"] += 1
    with pytest.raises(ValueError, match="inconsistent physical"):
        aggregate_storage([layouts[0], malformed])
