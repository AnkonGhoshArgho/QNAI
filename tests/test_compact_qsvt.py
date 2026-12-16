import cmath
import copy
from fractions import Fraction
import math

import numpy as np
import pytest

from qnli_v3.compact_qsvt import PhaseCertificationError, _active_flags, preparation_certificate, prepare_offsets
from qnli_v3.primitives import Emitter
from qnli_v3.resources import native_compile
from qnli_v3.validation import pack, permutation, sparse_evolve, state_error


def test_linear_suffix_flags_all_counts_and_arbitrary_outputs():
    for width in range(1, 9):
        emitter = Emitter()
        count, flags = emitter.alloc(width), emitter.alloc(width)
        nonempty = emitter.alloc(1)[0]
        _active_flags(emitter, count, flags, nonempty)
        assert len(emitter.qc.data) == 17 * width - 10
        for value in range(1 << width):
            wanted = sum(int(value > 1 << bit) << bit for bit in range(width))
            for initial in [0, (1 << width) - 1]:
                source = pack(count, value) | pack(flags, initial) | (int(value > 0) << nonempty)
                assert permutation(emitter.qc, source) == source ^ pack(flags, wanted)


@pytest.mark.parametrize('epsilon', [.5, .3, .1])
def test_compact_phase_convention_and_root_certificate(epsilon):
    metadata = preparation_certificate(epsilon)
    plan = metadata['phase_plan']
    assert metadata['constant_control_count'] == 2
    assert plan['root_certificate']['exact_phase_root_enclosed']
    order = plan['filter_order']
    damping = float(Fraction(plan['damping']))
    phases = [float.fromhex(value) for value in plan['projected_phases_hex']]
    for scalar in [0, .2, 1 / math.sqrt(2), .85, 1]:
        signal = np.array([[scalar, math.sqrt(1 - scalar * scalar)],
                           [math.sqrt(1 - scalar * scalar), -scalar]])
        matrix = np.eye(2, dtype=complex)
        for phase in phases:
            matrix = matrix @ np.diag([cmath.exp(1j * phase), cmath.exp(-1j * phase)]) @ signal
        target = (1 - damping) * scalar * sum(math.comb(2 * j, j) / 4 ** j * (1 - scalar * scalar) ** j
                                              for j in range(order + 1))
        assert abs(matrix[0, 0].real - target) < 2e-13


def test_compact_default_141_calls_and_two_controls():
    metadata = preparation_certificate(1e-10)
    assert metadata['filter_order'] == 70
    assert metadata['degree'] == 141
    assert metadata['base_preparation_calls'] == 141
    assert metadata['projected_phases'] == 141
    assert metadata['retained_real_part_qubits'] == 1
    assert metadata['retained_predicate_qubits'] == 1
    assert metadata['logical_state_error_bound'] < 5.1e-11


def test_compact_default_coherent_counts_zero_through_fifteen():
    emitter = Emitter()
    count, offset = emitter.alloc(4), emitter.alloc(4)
    empty, reference = emitter.alloc(1)[0], emitter.alloc(1)[0]
    metadata, retained = prepare_offsets(emitter, count, offset, empty, 1e-10)
    initial, expected = {}, {}
    for value in range(16):
        amplitude = cmath.exp(.17j * value) / 4
        source = pack(count, value) | ((value & 1) << reference)
        if not value:
            source |= 1 << empty
            expected[source] = amplitude
        else:
            for position in range(value):
                expected[source | pack(offset, position)] = amplitude / math.sqrt(value)
        initial[source] = amplitude
    actual = sparse_evolve(emitter.qc, initial, timeout=120)
    assert state_error(actual, expected) <= 1e-10
    assert len(retained) == 2
    assert emitter.qc.count_ops().get('paired_rz', 0) == 141
    assert emitter.qc.count_ops().get('paired_rz_dg', 0) == 141


def test_compact_frozen_plan_reverified_and_tampering_rejected():
    original = preparation_certificate(.5)
    replay = preparation_certificate(.5, phase_plan=original['phase_plan'])
    assert replay['phase_plan']['projected_phases_hex'] == original['phase_plan']['projected_phases_hex']
    broken = copy.deepcopy(original['phase_plan'])
    broken['projected_phases_hex'][0] = (float.fromhex(broken['projected_phases_hex'][0]) + .01).hex()
    with pytest.raises(PhaseCertificationError):
        preparation_certificate(.5, phase_plan=broken)


def test_compact_metadata_mutation_cannot_poison_certified_cache():
    first = preparation_certificate(.5)
    expected = first['phase_plan']['projected_phases_hex'][0]
    first['phase_plan']['projected_phases_hex'][0] = '0x0.0p+0'
    second = preparation_certificate(.5)
    assert second['phase_plan']['projected_phases_hex'][0] == expected


def test_compact_native_complex_counts_and_empty_phase():
    emitter = Emitter()
    count, offset = emitter.alloc(2), emitter.alloc(2)
    empty, reference = emitter.alloc(1)[0], emitter.alloc(1)[0]
    metadata, retained = prepare_offsets(emitter, count, offset, empty, .1)
    native, metrics = native_compile(emitter.qc, epsilon=metadata['native_synthesis_error_allowance'])
    initial, expected = {}, {}
    for value in range(4):
        amplitude = cmath.exp(.23j * value) / 2
        source = pack(count, value) | ((value & 1) << reference)
        if not value:
            source |= 1 << empty
            expected[source] = amplitude
        else:
            for position in range(value):
                expected[source | pack(offset, position)] = amplitude / math.sqrt(value)
        initial[source] = amplitude
    actual = sparse_evolve(native, initial, timeout=120)
    bound = metadata['logical_state_error_bound'] + metrics['synthesis_operator_error_bound']
    assert state_error(actual, expected) <= bound + 1e-11
    empty_indices = {address for address in actual.keys() | expected.keys()
                     if all(not (address >> bit) & 1 for bit in count)}
    assert math.sqrt(sum(abs(actual.get(address, 0) - expected.get(address, 0)) ** 2
                         for address in empty_indices)) < 1e-10
    assert len(retained) == 2
