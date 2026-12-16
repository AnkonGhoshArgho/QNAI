import cmath
import math

from qnli_v3.calibrated import prepare_offsets_calibrated
from qnli_v3.primitives import Emitter
from qnli_v3.resources import native_compile
from qnli_v3.validation import pack, sparse_evolve, state_error


def test_legacy_prefix_count_superposition_and_empty_native():
    e = Emitter("legacy_prefix")
    count, offset, empty, reference = e.alloc(4), e.alloc(4), e.alloc(1)[0], e.alloc(1)[0]
    metadata, retained = prepare_offsets_calibrated(e, count, offset, empty, 1e-6, 15)
    initial, ideal = {}, {}
    for value in range(16):
        weight = cmath.exp(0.23j * value) / 4
        base = pack(count, value) | ((value == 0) << empty) | ((value & 1) << reference)
        initial[base] = weight
        for j in range(max(1, value)):
            ideal[base | pack(offset, j)] = weight / math.sqrt(max(1, value))
    actual = sparse_evolve(e.qc, initial)
    assert state_error(actual, ideal) < 1e-10
    native, metrics = native_compile(e.qc, epsilon=metadata["native_synthesis_error_allowance"])
    native_state = sparse_evolve(native, initial)
    assert state_error(native_state, ideal) < 1e-6
    assert not retained
    assert metrics["synthesis_operator_error_bound"] + metadata["logical_state_error_bound"] < 1e-6
