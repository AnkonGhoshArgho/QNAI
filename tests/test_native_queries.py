import cmath
import math

from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import Records, build_snapshot
from qnli_v3.resources import native_compile
from qnli_v3.validation import ideal_range, pack, point_answer, sparse_evolve, state_error


def test_native_point_preserves_full_phase_outputs_and_external_reference():
    snapshot = build_snapshot(Records([0, 0, 1], [0, 1, 2], 1, 2), fanout=3, leaf_capacity=1, precision=1)
    query = build_point(snapshot, access="tile", tile_core=1, compression="delta")
    reference = query.emitter.alloc_fresh(1)[0]
    native, metrics = native_compile(query.circuit)
    initial, expected = {}, {}
    samples = [(0, 0), (0, 7), (1, 3), (1, 31)]
    for j, (x, y) in enumerate(samples):
        weight = cmath.exp(0.37j * j) / 2
        ref = (j & 1) << reference
        initial[pack(query.registers["query"], x) | pack(query.registers["answer"], y) | ref] = weight
        expected[pack(query.registers["query"], x) | pack(query.registers["answer"], y ^ point_answer(snapshot.records, x)) | ref] = weight
    actual = sparse_evolve(native, initial)
    assert state_error(actual, expected) < 1e-10
    assert metrics["synthesis_operator_error_bound"] == 0


def test_native_range_full_state_not_only_matching_probabilities():
    snapshot = build_snapshot(Records([0, 0, 1], [0, 1, 2], 1, 2), leaf_capacity=4, precision=1)
    query = build_range(snapshot, epsilon=0.1)
    reference = query.emitter.alloc_fresh(1)[0]
    native, metrics = native_compile(query.circuit,
                                     epsilon=query.metadata["preparation"]["native_synthesis_error_allowance"])
    initial, expected = {}, {}
    for j, (lower, upper) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        amplitude = cmath.exp(0.31j * j) / 2
        ref = (j & 1) << reference
        source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper) | ref
        initial[source] = amplitude
        for target, value in ideal_range(query, snapshot, lower, upper).items():
            expected[target | ref] = amplitude * value
    actual = sparse_evolve(native, initial)
    assert state_error(actual, expected) <= 0.1
    assert metrics["phase_alignment_used_in_audit"] is False
