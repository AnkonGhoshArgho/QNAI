import cmath
from fractions import Fraction
import math
import unittest

import numpy as np
from qiskit.quantum_info import Statevector

from qnli_v3.primitives import Emitter, equal_const
from qnli_v3.qsvt import preparation_certificate, prepare_offsets
from qnli_v3.resources import native_compile


class QsvtCertificateTests(unittest.TestCase):
    def test_requested_error_and_rotation_budgets(self):
        levels = []
        for epsilon in [0.5, 0.1, 1e-3, 1e-6, 1e-10]:
            certificate = preparation_certificate(epsilon, backend="recursive")
            levels.append(certificate["levels"])
            squared = Fraction(certificate["filter_error_squared_numerator"],
                               certificate["filter_error_squared_denominator"])
            filter_bound = Fraction.from_float(certificate["filter_state_error_bound"])
            phase_bound = Fraction.from_float(certificate["floating_phase_error_bound"])
            native = Fraction.from_float(certificate["native_rotation_factor_error"])
            self.assertGreaterEqual(filter_bound ** 2, squared)
            self.assertLessEqual(filter_bound + phase_bound +
                                 2 * certificate["projected_phases"] * native,
                                 Fraction.from_float(epsilon))
            self.assertEqual(certificate["base_preparation_calls"], 3 ** certificate["levels"])
        self.assertEqual(levels, sorted(levels))
        self.assertEqual(preparation_certificate(1e-10, backend="recursive")["levels"], 6)

    def test_invalid_or_unrepresentable_tolerances(self):
        for epsilon in [0, -0.1, 1, float("inf"), float("nan"), True, "0.1", 1e-15]:
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                preparation_certificate(epsilon, backend="recursive")


class QsvtCircuitTests(unittest.TestCase):
    def coherent_fixture(self):
        e = Emitter()
        count = e.alloc(2, "test_count")
        offset = e.alloc(2, "test_offset")
        empty = e.alloc(1, "test_empty")[0]
        reference = e.alloc(1, "test_reference")[0]
        e.qc.h(count[0])
        e.qc.h(count[1])
        e.qc.t(count[0])
        e.qc.sdg(count[1])
        equal_const(e, count, 0, empty)
        e.qc.cx(count[0], reference)
        return e, count, offset, empty, reference

    def test_coherent_counts_empty_branch_and_private_state(self):
        e, count, offset, empty, reference = self.coherent_fixture()
        metadata, retained = prepare_offsets(e, count, offset, empty, 0.5, backend="recursive")
        actual = Statevector.from_instruction(e.qc).data
        expected = np.zeros_like(actual)
        for value in range(4):
            weight = cmath.exp(1j * (math.pi / 4 * (value & 1) - math.pi / 2 * (value >> 1))) / 2
            base = sum(((value >> j) & 1) << bit for j, bit in enumerate(count))
            base |= (value & 1) << reference
            if not value:
                expected[base | (1 << empty)] = weight
            else:
                for index in range(value):
                    address = base | sum(((index >> j) & 1) << bit for j, bit in enumerate(offset))
                    expected[address] = weight / math.sqrt(value)
        error = float(np.linalg.norm(actual - expected))
        self.assertLess(error, metadata["logical_state_error_bound"])
        self.assertEqual(len(retained), metadata["levels"] + 1)
        empty_indices = [i for i in range(len(actual)) if all(not (i >> bit) & 1 for bit in count)]
        self.assertLess(np.linalg.norm((actual - expected)[empty_indices]), 1e-11)
        predicate = retained[-1]
        self.assertLess(sum(abs(amplitude) ** 2 for i, amplitude in enumerate(actual)
                            if (i >> predicate) & 1), 1e-20)

    def test_preparation_true_adjoint(self):
        e, count, offset, empty, reference = self.coherent_fixture()
        before = e.mark()
        prepare_offsets(e, count, offset, empty, 0.5, backend="recursive")
        e.uncompute(before)
        actual = Statevector.from_instruction(e.qc).data
        expected = np.zeros_like(actual)
        for value in range(4):
            index = sum(((value >> j) & 1) << bit for j, bit in enumerate(count))
            index |= (value & 1) << reference
            if not value:
                index |= 1 << empty
            expected[index] = cmath.exp(1j * (math.pi / 4 * (value & 1) - math.pi / 2 * (value >> 1))) / 2
        self.assertLess(float(np.linalg.norm(actual - expected)), 1e-10)

    def test_native_synthesis_preserves_empty_relative_phase(self):
        e, count, offset, empty, reference = self.coherent_fixture()
        metadata, retained = prepare_offsets(e, count, offset, empty, 0.5, backend="recursive")
        native, metrics = native_compile(e.qc, epsilon=metadata["native_synthesis_error_allowance"])
        logical = Statevector.from_instruction(e.qc).data
        actual = Statevector.from_instruction(native).data
        self.assertLess(float(np.linalg.norm(actual - logical)), metrics["synthesis_operator_error_bound"])
        empty_indices = [i for i in range(len(actual)) if all(not (i >> bit) & 1 for bit in count)]
        self.assertLess(float(np.linalg.norm((actual - logical)[empty_indices])), 1e-10)
        self.assertEqual(metrics["paired_rotation_factors"], 2 * metadata["projected_phases"])
        self.assertTrue(metrics["preserved_circuit_global_phase"])

    def test_retained_controls_never_reuse_historical_scratch(self):
        e, count, offset, empty, reference = self.coherent_fixture()
        historical = e.alloc(5)
        for bit in historical:
            e.qc.cx(count[0], bit)
            e.qc.cx(count[0], bit)
        e.free(historical)
        _, retained = prepare_offsets(e, count, offset, empty, 0.5, backend="recursive")
        self.assertFalse(set(retained) & set(historical))


if __name__ == "__main__":
    unittest.main()
