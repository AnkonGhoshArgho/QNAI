from __future__ import annotations

from functools import lru_cache
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import io
import math
import time

import numpy as np
import qiskit
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.quantum_info import Operator
from qiskit.synthesis import gridsynth_rz


NATIVE_BASIS = ("x", "h", "s", "sdg", "t", "tdg", "cx")


class ResourceLimit(RuntimeError):
    pass


def _ia(left, right):
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        lower = left[0] + right[0]
        context.rounding = ROUND_CEILING
        upper = left[1] + right[1]
    return lower, upper


def _ineg(value):
    return -value[1], -value[0]


def _im(left, right):
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        lower = min(a * b for a in left for b in right)
        context.rounding = ROUND_CEILING
        upper = max(a * b for a in left for b in right)
    return lower, upper


def _isqrt(value):
    return value[0].sqrt().next_minus(), value[1].sqrt().next_plus()


def _irational(value):
    value = Fraction(value)
    with localcontext() as context:
        context.rounding = ROUND_FLOOR
        lower = Decimal(value.numerator) / Decimal(value.denominator)
        context.rounding = ROUND_CEILING
        upper = Decimal(value.numerator) / Decimal(value.denominator)
    return lower, upper


def _ca(left, right):
    return _ia(left[0], right[0]), _ia(left[1], right[1])


def _cneg(value):
    return _ineg(value[0]), _ineg(value[1])


def _cm(left, right):
    return (_ia(_im(left[0], right[0]), _ineg(_im(left[1], right[1]))),
            _ia(_im(left[0], right[1]), _im(left[1], right[0])))


def _trigonometric_intervals(angle):
    argument = Fraction.from_float(float(angle)) / 2
    doublings = 0
    while abs(argument) > Fraction(1, 8):
        argument /= 2
        doublings += 1
    goal = Fraction(1, 10 ** 110)

    def series(sine):
        term = argument if sine else Fraction(1)
        total = term
        for index in range(1, 256):
            denominator = (2 * index) * (2 * index + 1) if sine else (2 * index - 1) * (2 * index)
            following = -term * argument * argument / denominator
            if abs(following) < goal:
                return _irational(total - abs(following))[0], _irational(total + abs(following))[1]
            total += following
            term = following
        raise RuntimeError("Trigonometric interval series did not converge within its finite work limit")

    sine, cosine = series(True), series(False)
    for _ in range(doublings):
        sine, cosine = (_im(_irational(2), _im(sine, cosine)),
                        _ia(_im(cosine, cosine), _ineg(_im(sine, sine))))
    return cosine, sine


def _interval_rotation_bound(circuit, angle, phase_units):
    with localcontext() as context:
        context.prec = 90
        zero, one = _irational(0), _irational(1)
        h = _isqrt(_irational(Fraction(1, 2)))
        czero, cone = (zero, zero), (one, zero)
        matrix = [[cone, czero], [czero, cone]]
        for instruction in circuit.data:
            name = instruction.operation.name
            if name == "x":
                matrix = [matrix[1], matrix[0]]
            elif name == "h":
                matrix = [[_cm((h, zero), _ca(matrix[0][column], matrix[1][column]))
                           for column in range(2)],
                          [_cm((h, zero), _ca(matrix[0][column], _cneg(matrix[1][column])))
                           for column in range(2)]]
            elif name in ("s", "sdg", "t", "tdg"):
                phase = {"s": (zero, one), "sdg": (zero, _ineg(one)),
                         "t": (h, h), "tdg": (h, _ineg(h))}[name]
                matrix[1] = [_cm(phase, entry) for entry in matrix[1]]
            else:
                raise ValueError("Interval rotation audit requires a one-qubit Clifford+T circuit")
        cosine_eighth = _isqrt(_im(_ia(one, h), _irational(Fraction(1, 2))))
        sine_eighth = _isqrt(_im(_ia(one, _ineg(h)), _irational(Fraction(1, 2))))
        phase = cone
        for _ in range(phase_units % 16):
            phase = _cm(phase, (cosine_eighth, sine_eighth))
        matrix = [[_cm(phase, entry) for entry in row] for row in matrix]
        cosine, sine = _trigonometric_intervals(angle)
        ideal = [[(cosine, _ineg(sine)), czero], [czero, (cosine, sine)]]
        total = Decimal(0)
        with localcontext() as upper_context:
            upper_context.rounding = ROUND_CEILING
            for row in range(2):
                for column in range(2):
                    difference = _ca(matrix[row][column], _cneg(ideal[row][column]))
                    for interval in difference:
                        absolute = max(abs(value) for value in interval)
                        total += absolute * absolute
        upper = total.sqrt().next_plus()
        bound = float(upper)
        if Decimal.from_float(bound) < upper:
            bound = math.nextafter(bound, math.inf)
        return bound


@lru_cache(maxsize=1)
def _ccx_template():
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    compiled = transpile(circuit, basis_gates=list(NATIVE_BASIS), optimization_level=0,
                         seed_transpiler=173)
    if float(compiled.global_phase) != 0:
        raise RuntimeError("The exact Toffoli template has an unexpected global phase")
    return compiled


@lru_cache(maxsize=1024)
def _rotation(angle, epsilon):
    circuit = gridsynth_rz(angle, epsilon=epsilon)
    if set(circuit.count_ops()) - set(NATIVE_BASIS):
        circuit = transpile(circuit, basis_gates=list(NATIVE_BASIS),
                            optimization_level=0, seed_transpiler=173)
    actual = np.asarray(Operator(circuit).data)
    ideal = np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    observed = float(np.linalg.norm(actual - ideal, ord=2))
    roundoff = 128 * np.finfo(float).eps * (len(circuit.data) + 4)
    if observed > epsilon + roundoff:
        raise RuntimeError("Synthesized rotation failed its strict operator-error audit")
    phase = float(circuit.global_phase)
    units = round(phase / (math.pi / 8))
    represented = units * math.pi / 8
    phase_bound = math.fsum((abs(phase - represented),
                            abs(units) * math.ulp(math.pi) / 16,
                            math.ulp(units * math.pi) / 16)) if units else abs(phase)
    phase_bound = math.nextafter(phase_bound, math.inf) if phase_bound else 0.0
    if abs(phase - represented) > 64 * math.ulp(math.pi):
        raise RuntimeError("Synthesized Clifford+T rotation has an unsupported global phase")
    certified_bound = _interval_rotation_bound(circuit, angle, units)
    return circuit, observed, roundoff, units, phase_bound, certified_bound


def _t_depth(circuit):
    layers = [0] * circuit.num_qubits
    for instruction in circuit.data:
        bits = [circuit.find_bit(bit).index for bit in instruction.qubits]
        if not bits:
            continue
        layer = max(layers[bit] for bit in bits)
        layer += instruction.operation.name in ("t", "tdg")
        for bit in bits:
            layers[bit] = layer
    return max(layers, default=0)


def _restore_rotation(row, angle, epsilon):
    if row.get("angle_hex") != angle.hex() or row.get("epsilon_hex") != epsilon.hex():
        raise ValueError("Frozen rotation angle or allowance differs from the query")
    units = row.get("phase_units_pi_over_8")
    if isinstance(units, bool) or not isinstance(units, int):
        raise ValueError("Frozen rotation phase units must be an integer")
    names = row.get("native_gate_sequence")
    if not isinstance(names, list) or any(not isinstance(name, str) or name not in set(NATIVE_BASIS) - {"cx"} for name in names):
        raise ValueError("Frozen rotation must contain one-qubit native gates")
    circuit = QuantumCircuit(1)
    for name in names:
        getattr(circuit, name)(0)
    circuit.global_phase = (units % 16) * math.pi / 8
    observed = float(np.linalg.norm(np.asarray(Operator(circuit).data)
                                   - np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]), ord=2))
    certified = _interval_rotation_bound(circuit, angle, units)
    roundoff = 128 * np.finfo(float).eps * (len(circuit.data) + 4)
    return circuit, observed, roundoff, units, 0.0, certified


def native_compile(qc, epsilon=1e-6, max_gates=3_000_000, max_logical_gates=1_000_000,
                   rotation_catalog=None):
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Synthesis epsilon must be positive and finite")
    try:
        logical_global_phase = float(qc.global_phase)
    except (TypeError, ValueError) as error:
        raise ValueError("A finite bound global phase is required") from error
    if not math.isfinite(logical_global_phase) or not 0 <= logical_global_phase < 2 * math.pi:
        raise ValueError("The logical global phase must be finite and normalized")
    if max_gates is not None and max_gates < 0:
        raise ValueError("Native gate cap must be nonnegative or None")
    if max_logical_gates is not None and max_logical_gates < 0:
        raise ValueError("Logical gate cap must be nonnegative or None")
    if max_logical_gates is not None and len(qc.data) > max_logical_gates:
        raise ResourceLimit("Logical gate cap exceeded")
    allowed = set(NATIVE_BASIS) | {"ccx", "rz", "paired_rz", "paired_rz_dg", "id", "barrier"}
    unexpected = set(qc.count_ops()) - allowed
    if unexpected:
        raise ValueError(f"Unsupported logical operations: {sorted(unexpected)}")
    if qc.num_clbits:
        raise ValueError("Native query circuits cannot contain classical bits")
    rotations = sum(instruction.operation.name in ("rz", "paired_rz", "paired_rz_dg")
                    for instruction in qc.data)
    local_epsilon = epsilon / (4 * max(1, rotations))
    if local_epsilon == 0:
        raise ValueError("Synthesis allowance underflows floating-point representation")
    started = time.perf_counter()
    compiled = QuantumCircuit(qc.num_qubits, name=f"{qc.name}_native")
    compiled.global_phase = qc.global_phase
    observed_sum = 0.0
    roundoff_sum = 0.0
    pair_count = 0
    rotation_count = 0
    phase_units = 0
    phase_bounds = []
    certified_rotation_bounds = []
    restored = {}
    if rotation_catalog is not None:
        if not isinstance(rotation_catalog, list):
            raise ValueError("Frozen rotation catalog must be a list")
        for row in rotation_catalog:
            if not isinstance(row, dict):
                raise ValueError("Frozen rotation catalog entries must be objects")
            key = row.get("angle_hex"), row.get("epsilon_hex")
            if not all(isinstance(value, str) for value in key):
                raise ValueError("Frozen rotation keys must be hexadecimal strings")
            if key in restored:
                raise ValueError("Frozen rotation catalog contains a duplicate factor")
            restored[key] = row
    restored_cache = {}
    emitted_catalog = {}
    for instruction in qc.data:
        operation = instruction.operation
        name = operation.name
        bits = [qc.find_bit(bit).index for bit in instruction.qubits]
        if name in NATIVE_BASIS:
            compiled.append(operation, bits)
        elif name == "ccx":
            compiled.compose(_ccx_template(), qubits=bits, inplace=True)
        elif name in ("rz", "paired_rz", "paired_rz_dg"):
            angle = float(operation.params[0])
            if not math.isfinite(angle):
                raise ValueError("Logical rotation angle must be finite")
            key = angle.hex(), local_epsilon.hex()
            if rotation_catalog is None:
                rotation = _rotation(angle, local_epsilon)
            else:
                if key not in restored:
                    raise ValueError("Frozen rotation catalog is missing a required factor")
                if key not in restored_cache:
                    restored_cache[key] = _restore_rotation(restored[key], angle, local_epsilon)
                rotation = restored_cache[key]
            synthesized, observed, roundoff, units, phase_bound, certified_bound = rotation
            if key not in emitted_catalog:
                emitted_catalog[key] = {
                    "angle_hex": key[0], "epsilon_hex": key[1],
                    "phase_units_pi_over_8": units,
                    "native_gate_sequence": [item.operation.name for item in synthesized.data],
                    "interval_frobenius_error_bound": certified_bound,
                    "pair_keys": [],
                }
            label = operation.label
            if label is not None and label not in emitted_catalog[key]["pair_keys"]:
                emitted_catalog[key]["pair_keys"].append(label)
            synthesized = synthesized.copy()
            synthesized.global_phase = 0
            if name == "paired_rz_dg":
                synthesized = synthesized.inverse()
                units = -units
            compiled.compose(synthesized, qubits=bits, inplace=True)
            phase_units += units
            phase_bounds.append(phase_bound)
            certified_rotation_bounds.append(certified_bound)
            observed_sum += observed
            roundoff_sum += roundoff
            rotation_count += 1
            pair_count += name != "rz"
        if max_gates is not None and len(compiled.data) > max_gates:
            raise ResourceLimit("Native gate cap exceeded")
    operations = dict(compiled.count_ops())
    if rotation_catalog is not None and set(restored) != set(emitted_catalog):
        raise ValueError("Frozen rotation catalog contains unused factors")
    if set(operations) - set(NATIVE_BASIS):
        raise RuntimeError("Native compiler emitted an operation outside its declared basis")
    stream = io.BytesIO()
    qpy.dump(qc, stream)
    reduced_units = phase_units % 16
    final_phase_rounding = 0.0
    if reduced_units:
        compiled.global_phase = logical_global_phase + reduced_units * math.pi / 8
        final_phase_rounding = 64 * math.ulp(math.pi)
    phase_representation_bound = math.fsum(phase_bounds + [final_phase_rounding])
    if phase_representation_bound:
        phase_representation_bound = math.nextafter(phase_representation_bound, math.inf)
    contract_bound = math.fsum(certified_rotation_bounds + [final_phase_rounding])
    if contract_bound:
        contract_bound = math.nextafter(contract_bound, math.inf)
    if contract_bound > epsilon:
        raise ValueError("Synthesized circuit does not meet the interval-certified operator-error allowance")
    metrics = {
        "status": "COMPILED",
        "metric_source": "ACTUAL_EMITTED_CIRCUIT",
        "logical_qubits": qc.num_qubits,
        "peak_qubits": qc.num_qubits,
        "logical_gates": len(qc.data),
        "logical_operations": dict(qc.count_ops()),
        "compiled_gates": len(compiled.data),
        "native_gates": len(compiled.data),
        "compiled_operations": operations,
        "native_operations": operations,
        "cx_count": operations.get("cx", 0),
        "toffoli_count": dict(qc.count_ops()).get("ccx", 0),
        "t_count": operations.get("t", 0) + operations.get("tdg", 0),
        "t_depth": _t_depth(compiled),
        "circuit_depth": compiled.depth(),
        "native_basis": list(NATIVE_BASIS),
        "optimization_level": 0,
        "compiler_policy": "EXACT_7T_CCX_AND_PAIRED_GRIDSYNTH_RZ",
        "qiskit_version": qiskit.__version__,
        "compile_seconds": time.perf_counter() - started,
        "circuit_description_bytes_qpy": stream.tell(),
        "rotation_count": rotation_count,
        "rotation_catalog": list(emitted_catalog.values()),
        "rotation_catalog_source": "GENERATED" if rotation_catalog is None else "FROZEN_AND_INTERVAL_REVALIDATED",
        "paired_rotation_factors": pair_count,
        "synthesis_epsilon_target": epsilon,
        "per_rotation_contract_allowance": local_epsilon if rotations else 0.0,
        "synthesis_operator_error_bound": contract_bound,
        "global_phase_exact_pi_over_8_units": phase_units,
        "global_phase_representation_error_bound": phase_representation_bound,
        "global_phase_accumulation_policy": "INTEGER_PI_OVER_8_UNITS_WITH_ONE_FINAL_EVALUATION",
        "interval_rotation_operator_error_sum": math.nextafter(math.fsum(certified_rotation_bounds), math.inf) if certified_rotation_bounds else 0.0,
        "final_global_phase_rounding_error_bound": final_phase_rounding,
        "interval_arithmetic_decimal_precision": 90,
        "interval_certificate_method": "DIRECTED_DECIMAL_CLIFFORD_T_MATRIX_AND_RATIONAL_TAYLOR_TRIGONOMETRY",
        "strict_local_operator_error_observed_sum": observed_sum,
        "numerical_audit_roundoff_allowance_sum": roundoff_sum,
        "preserved_circuit_global_phase": True,
        "phase_alignment_used_in_audit": False,
        "paired_inverse_policy": "EXACT_ADJOINT_OF_SAME_SYNTHESIZED_FACTOR",
        "synthesis_error_status": "INTERVAL_CERTIFIED_BINARY64_LOGICAL_ANGLES",
        "synthesis_error_scope": "EMITTED_CIRCUIT_VERSUS_BINARY64_LOGICAL_ROTATION_ANGLES",
        "is_formal_numerical_certificate": False,
        "synthesis_reference": "https://arxiv.org/abs/1403.2975",
        "hardware_throughput": None,
        "throughput_status": "NOT_MEASURED",
    }
    return compiled, metrics
