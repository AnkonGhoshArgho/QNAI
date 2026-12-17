import itertools
import math
import copy
import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qnli_v3.primitives import (
    Emitter, EmissionLimit, emission_limits, add_const, add_register, affine_accumulate, multiply_accumulate, controlled_h,
    equal_const, less_const, less_register, mcx, paired_rz, sparse_qrom,
)
from qnli_v3.resources import ResourceLimit, native_compile


def basis_batch(circuit, states):
    mask = (1 << len(states)) - 1
    wires = [sum(((state >> bit) & 1) << index for index, state in enumerate(states))
             for bit in range(circuit.num_qubits)]
    for instruction in circuit.data:
        bits = [circuit.find_bit(bit).index for bit in instruction.qubits]
        if instruction.operation.name == "x":
            wires[bits[0]] ^= mask
        elif instruction.operation.name == "cx":
            wires[bits[1]] ^= wires[bits[0]]
        elif instruction.operation.name == "ccx":
            wires[bits[2]] ^= wires[bits[0]] & wires[bits[1]]
        else:
            raise ValueError(instruction.operation.name)
    return [sum(((wire >> index) & 1) << bit for bit, wire in enumerate(wires))
            for index in range(len(states))]


class PrimitiveTests(unittest.TestCase):
    def test_mcx_all_controls_and_arbitrary_target(self):
        for width in range(7):
            emitter = Emitter()
            controls, target = emitter.alloc(width), emitter.alloc(1)[0]
            mcx(emitter, controls, target)
            states = list(range(1 << (width + 1)))
            expected = [state ^ ((int((state & ((1 << width) - 1)) == (1 << width) - 1)) << width)
                        for state in states]
            self.assertEqual(basis_batch(emitter.qc, states), expected)

    def test_constant_predicates(self):
        for width in range(5):
            for value in range(-1, (1 << width) + 2):
                for operation, predicate in ((equal_const, lambda a, b: a == b),
                                             (less_const, lambda a, b: a < b)):
                    emitter = Emitter()
                    bits, target, control = emitter.alloc(width), emitter.alloc(1)[0], emitter.alloc(1)[0]
                    operation(emitter, bits, value, target, controls=[control])
                    states = list(range(1 << (width + 2)))
                    expected = [state ^ ((predicate(state & ((1 << width) - 1), value)
                                          and ((state >> (width + 1)) & 1)) << width)
                                for state in states]
                    self.assertEqual(basis_batch(emitter.qc, states), expected)

    def test_register_comparison(self):
        for width in range(1, 5):
            emitter = Emitter()
            left, right = emitter.alloc(width), emitter.alloc(width)
            target, control = emitter.alloc(1)[0], emitter.alloc(1)[0]
            less_register(emitter, left, right, target, controls=[control])
            states = list(range(1 << (2 * width + 2)))
            mask = (1 << width) - 1
            expected = [state ^ (((state & mask) < ((state >> width) & mask)
                                  and ((state >> (2 * width + 1)) & 1)) << (2 * width))
                        for state in states]
            self.assertEqual(basis_batch(emitter.qc, states), expected)

    def test_modular_additions_and_affine_arbitrary_target(self):
        for width in range(1, 5):
            modulus = 1 << width
            for value in range(-modulus - 1, modulus + 1):
                emitter = Emitter()
                bits, control = emitter.alloc(width), emitter.alloc(1)[0]
                add_const(emitter, bits, value, controls=[control])
                states = list(range(2 * modulus))
                expected = [((state & (modulus - 1)) + value * (state >> width)) % modulus
                            | (state & modulus) for state in states]
                self.assertEqual(basis_batch(emitter.qc, states), expected)
        for source_width, target_width in itertools.product(range(1, 4), repeat=2):
            for a, b in ((1, 0), (2, 0), (-3, 5), (5, -9)):
                emitter = Emitter()
                source, target = emitter.alloc(source_width), emitter.alloc(target_width)
                control = emitter.alloc(1)[0]
                affine_accumulate(emitter, source, target, a, b, controls=[control])
                states = list(range(1 << (source_width + target_width + 1)))
                source_mask = (1 << source_width) - 1
                target_mask = (1 << target_width) - 1
                expected = []
                for state in states:
                    x = state & source_mask
                    y = (state >> source_width) & target_mask
                    active = state >> (source_width + target_width)
                    result = (y + active * (a * x + b)) & target_mask
                    expected.append(x | (result << source_width)
                                    | (active << (source_width + target_width)))
                self.assertEqual(basis_batch(emitter.qc, states), expected)
            emitter = Emitter()
            source, target = emitter.alloc(source_width), emitter.alloc(target_width)
            add_register(emitter, source, target)
            states = list(range(1 << (source_width + target_width)))
            expected = [(state & ((1 << source_width) - 1))
                        | (((((state >> source_width) + (state & ((1 << source_width) - 1)))
                             % (1 << target_width))) << source_width) for state in states]
            self.assertEqual(basis_batch(emitter.qc, states), expected)

    def test_sparse_qrom_outputs_invalid_addresses_and_cleanup(self):
        for width in range(5):
            rows = {index: ((index * 5) ^ 3) & 7 for index in range(1 << width) if index % 3 != 1}
            emitter = Emitter()
            address, target = emitter.alloc(width), emitter.alloc(3)
            sparse_qrom(emitter, address, target, rows)
            states = list(range(1 << (width + 3)))
            mask = (1 << width) - 1
            expected = [state ^ (rows.get(state & mask, 0) << width) for state in states]
            self.assertEqual(basis_batch(emitter.qc, states), expected)
            self.assertEqual(basis_batch(emitter.qc.inverse(), expected), states)

    def test_qrom_preserves_complex_entanglement(self):
        emitter = Emitter()
        reference, address, target = emitter.alloc(1)[0], emitter.alloc(2), emitter.alloc(2)
        sparse_qrom(emitter, address, target, {0: 1, 2: 3})
        preparation = QuantumCircuit(emitter.qc.num_qubits)
        preparation.h(reference)
        preparation.t(reference)
        preparation.cx(reference, address[0])
        preparation.h(address[1])
        preparation.h(target[0])
        preparation.s(target[0])
        before = np.asarray(Statevector.from_instruction(preparation).data)
        actual = np.asarray(Statevector(before).evolve(emitter.qc).data)
        expected = np.zeros_like(actual)
        for index, amplitude in enumerate(before):
            key = ((index >> address[0]) & 1) | (((index >> address[1]) & 1) << 1)
            word = {0: 1, 2: 3}.get(key, 0)
            destination = index ^ sum(((word >> bit) & 1) << target[bit] for bit in range(2))
            expected[destination] = amplitude
        self.assertLess(np.linalg.norm(actual - expected), 1e-13)

    def test_linear_ripple_register_addition_with_external_controls(self):
        for source_width, target_width in itertools.product(range(1, 5), repeat=2):
            emitter = Emitter()
            source, target, controls = emitter.alloc(source_width), emitter.alloc(target_width), emitter.alloc(2)
            add_register(emitter, source, target, controls)
            states = list(range(1 << (source_width + target_width + 2)))
            source_mask, target_mask = (1 << source_width) - 1, (1 << target_width) - 1
            expected = []
            for state in states:
                x, y = state & source_mask, (state >> source_width) & target_mask
                guard = state >> (source_width + target_width)
                result = (y + (x if guard == 3 else 0)) & target_mask
                expected.append(x | (result << source_width)
                                | (guard << (source_width + target_width)))
            self.assertEqual(basis_batch(emitter.qc, states), expected)
            self.assertEqual(basis_batch(emitter.qc.inverse(), expected), states)

    def test_quantum_coefficient_multiplication_arbitrary_accumulator(self):
        for source_width, coefficient_width, target_width in itertools.product(range(1, 4), range(1, 4), range(1, 5)):
            emitter = Emitter()
            source = emitter.alloc(source_width)
            coefficient = emitter.alloc(coefficient_width)
            target = emitter.alloc(target_width)
            multiply_accumulate(emitter, source, coefficient, target)
            states = list(range(1 << (source_width + coefficient_width + target_width)))
            expected = []
            for state in states:
                x = state & ((1 << source_width) - 1)
                a = (state >> source_width) & ((1 << coefficient_width) - 1)
                y = state >> (source_width + coefficient_width)
                value = (y + a * x) % (1 << target_width)
                expected.append(x | (a << source_width) | (value << (source_width + coefficient_width)))
            self.assertEqual(basis_batch(emitter.qc, states), expected)
            self.assertEqual(basis_batch(emitter.qc.inverse(), expected), states)

    def test_compiled_multiplication_preserves_coherent_phases_and_cleans_work(self):
        emitter = Emitter()
        source, coefficient, target = emitter.alloc(2), emitter.alloc(2), emitter.alloc(2)
        multiply_accumulate(emitter, source, coefficient, target)
        rng = np.random.default_rng(63)
        values = rng.normal(size=64) + 1j * rng.normal(size=64)
        values /= np.linalg.norm(values)
        initial = np.zeros(1 << emitter.qc.num_qubits, dtype=complex)
        initial[:64] = values
        expected = np.zeros_like(initial)
        for state, amplitude in enumerate(values):
            x, a, y = state & 3, (state >> 2) & 3, state >> 4
            expected[x | (a << 2) | (((y + a * x) % 4) << 4)] = amplitude
        native, _ = native_compile(emitter.qc)
        actual = Statevector(initial).evolve(native)
        self.assertLess(np.linalg.norm(actual.data - expected), 1e-12)
        restored = actual.evolve(native.inverse())
        self.assertLess(np.linalg.norm(restored.data - initial), 1e-12)

    def test_exact_controlled_h(self):
        emitter = Emitter()
        control, target = emitter.alloc(1)[0], emitter.alloc(1)[0]
        controlled_h(emitter, control, target)
        ideal = QuantumCircuit(2)
        ideal.ch(0, 1)
        self.assertEqual(len(emitter.qc.data), 13)
        self.assertLess(np.linalg.norm(Operator(emitter.qc).data - Operator(ideal).data, 2), 2e-15)

    def test_allocator_and_uncompute(self):
        emitter = Emitter()
        first = emitter.alloc(3, "first")
        temporary = emitter.alloc(2)
        emitter.free(temporary)
        self.assertEqual(emitter.alloc(2), temporary)
        self.assertEqual(emitter.peak_live, 5)
        mark = emitter.mark()
        emitter.qc.h(first[0])
        emitter.qc.t(first[1])
        emitter.qc.cx(first[0], first[2])
        paired_rz(emitter, 0.37, first[2], pair_key="test")
        emitter.uncompute(mark)
        self.assertLess(np.linalg.norm(Operator(emitter.qc).data - np.eye(32), 2), 1e-14)
        with self.assertRaises(ValueError):
            emitter.free([100])

    def test_emission_caps_are_incremental_and_context_is_restored(self):
        with emission_limits(max_qubits=3, max_gates=2):
            emitter = Emitter()
            first = emitter.alloc(2)
            emitter.free(first)
            self.assertEqual(emitter.alloc(2), first)
            with self.assertRaises(EmissionLimit):
                emitter.alloc_fresh(2)
            self.assertEqual(emitter.qc.num_qubits, 2)
            with self.assertRaises(EmissionLimit):
                emitter.alloc(2)
            emitter.qc.x(first[0])
            paired_rz(emitter, 0.37, first[1])
            with self.assertRaises(EmissionLimit):
                emitter.qc.cx(*first)
            self.assertEqual(len(emitter.qc.data), 2)
            with self.assertRaises(EmissionLimit):
                emitter.uncompute(1)
            with emission_limits(max_qubits=20, max_gates=20):
                with self.assertRaises(EmissionLimit):
                    Emitter().alloc(4)
        unconstrained = Emitter()
        bits = unconstrained.alloc(5)
        unconstrained.qc.x(bits)
        self.assertEqual(len(unconstrained.qc.data), 5)
        with emission_limits(max_gates=1):
            emitter = Emitter()
            bits = emitter.alloc(3)
            with self.assertRaises(EmissionLimit):
                emitter.qc.h(bits)
            self.assertEqual(len(emitter.qc.data), 1)
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                with emission_limits(max_qubits=value):
                    pass

    def test_native_interval_certificate_and_phase_fault(self):
        from qnli_v3.resources import _interval_rotation_bound
        identity = QuantumCircuit(1)
        self.assertLess(_interval_rotation_bound(identity, 0.0, 0), 1e-80)
        self.assertGreater(_interval_rotation_bound(identity, 0.0, 1), 0.5)
        emitter = Emitter()
        target = emitter.alloc(1)[0]
        emitter.qc.rz(0.37, target)
        compiled, metrics = native_compile(emitter.qc, epsilon=1e-9)
        self.assertEqual(metrics["synthesis_error_status"], "INTERVAL_CERTIFIED_BINARY64_LOGICAL_ANGLES")
        actual = float(np.linalg.norm(Operator(compiled).data - Operator(emitter.qc).data, 2))
        self.assertLess(actual, metrics["synthesis_operator_error_bound"] + 1e-13)
        self.assertLess(metrics["synthesis_operator_error_bound"], 1e-9)
        replay, replay_metrics = native_compile(emitter.qc, epsilon=1e-9,
                                                rotation_catalog=metrics["rotation_catalog"])
        self.assertEqual(metrics["native_operations"], replay_metrics["native_operations"])
        self.assertLess(np.linalg.norm(Operator(compiled).data - Operator(replay).data, 2), 1e-14)
        self.assertEqual(replay_metrics["rotation_catalog_source"], "FROZEN_AND_INTERVAL_REVALIDATED")
        corrupted = copy.deepcopy(metrics["rotation_catalog"])
        corrupted[0]["native_gate_sequence"].append("x")
        with self.assertRaises(ValueError):
            native_compile(emitter.qc, epsilon=1e-9, rotation_catalog=corrupted)
        with self.assertRaises(ValueError):
            native_compile(emitter.qc, epsilon=1e-9, rotation_catalog=[])

    def test_native_counts_phases_and_paired_cancellation(self):
        emitter = Emitter()
        guard, sign, target = emitter.alloc(1)[0], emitter.alloc(1)[0], emitter.alloc(1)[0]
        emitter.qc.cx(sign, target)
        paired_rz(emitter, math.pi / 3, target, pair_key="guard")
        emitter.qc.cx(guard, target)
        paired_rz(emitter, math.pi / 3, target, pair_key="guard", inverse=True)
        emitter.qc.cx(guard, target)
        emitter.qc.cx(sign, target)
        compiled, metrics = native_compile(emitter.qc, epsilon=1e-7)
        actual, ideal = Operator(compiled).data, Operator(emitter.qc).data
        self.assertLess(np.linalg.norm(actual - ideal, 2), 1e-7)
        empty_indices = [index for index in range(8) if not index & 1]
        self.assertLess(np.linalg.norm(actual[:, empty_indices] - np.eye(8)[:, empty_indices]), 1e-12)
        self.assertEqual(metrics["paired_rotation_factors"], 2)
        self.assertFalse(metrics["phase_alignment_used_in_audit"])
        self.assertEqual(metrics["native_gates"], len(compiled.data))
        emitter = Emitter()
        bits = emitter.alloc(3)
        emitter.qc.ccx(*bits)
        compiled, metrics = native_compile(emitter.qc, epsilon=1e-7)
        self.assertEqual(metrics["t_count"], 7)
        self.assertEqual(metrics["toffoli_count"], 1)
        self.assertLess(np.linalg.norm(Operator(compiled).data - Operator(emitter.qc).data, 2), 1e-14)
        with self.assertRaises(ResourceLimit):
            native_compile(emitter.qc, max_gates=0)
        with self.assertRaises(ValueError):
            native_compile(emitter.qc, epsilon=0)


if __name__ == "__main__":
    unittest.main()
