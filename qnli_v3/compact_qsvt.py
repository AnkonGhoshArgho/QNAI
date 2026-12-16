from fractions import Fraction
from functools import lru_cache
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from mpmath.ctx_mp import MPContext
from mpmath.ctx_iv import MPIntervalContext

from .primitives import controlled_h, equal_const, less_register, paired_rz


class PhaseCertificationError(ValueError):
    pass


def _fraction(value):
    return Fraction(str(value))


def _upper_float(value):
    value = Fraction(value)
    result = float(value)
    while Fraction.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _sqrt_upper(value):
    result = math.nextafter(math.sqrt(float(value)), math.inf)
    while Fraction.from_float(result) ** 2 < value:
        result = math.nextafter(result, math.inf)
    return result


def _settings(epsilon):
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be a finite real number between zero and one")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be a finite real number between zero and one")
    requested = Fraction.from_float(epsilon)
    allowance = requested / 2
    order = 0
    while Fraction(2) ** (1 - order) >= allowance * allowance:
        order += 1
    deficit = Fraction(2) ** (1 - order)
    damping = min(allowance * allowance / 64, (allowance * allowance - deficit) / 8)
    return epsilon, order, damping, deficit + 2 * damping


def _chebyshev_coefficients(order):
    normalization = Fraction((2 * order + 1) * math.comb(2 * order, order), 4 ** order)
    result = [Fraction(0) for _ in range(order + 1)]
    for power in range(order + 1):
        coefficient = normalization * Fraction((-1) ** power * math.comb(order, power), 2 * power + 1)
        degree = 2 * power + 1
        for index in range(power + 1):
            result[(degree - 2 * index - 1) // 2] += coefficient * Fraction(math.comb(degree, index), 2 ** (degree - 1))
    return result


def _node_jacobian(trigonometry, node):
    size = len(trigonometry)
    scalar, tangent, cosine, sine = node
    left = [None] * size
    left[-1] = (0, 1, 0)
    for index in range(size - 2, -1, -1):
        x, y, z = left[index + 1]
        c, s = trigonometry[index + 1]
        x, y = x * c + y * s, -x * s + y * c
        left[index] = (x * cosine + z * sine, y, -x * sine + z * cosine)
    right = (scalar, 0, tangent)
    jacobian = []
    for index in range(size):
        x, y, z = right
        c, s = trigonometry[index]
        lx, ly, _ = left[index]
        jacobian.append(2 * (lx * (-s * x - c * y) + ly * (c * x - s * y)))
        value = s * x + c * y
        if index + 1 < size:
            x, y = c * x - s * y, s * x + c * y
            right = (cosine * x - sine * z, y, sine * x + cosine * z)
    return value, jacobian


def _target(context, scalar, order, scale):
    power = context.mpf(1)
    total = context.mpf(0)
    residual = 1 - scalar * scalar
    for index in range(order + 1):
        total += context.mpf(math.comb(2 * index, index)) / (4 ** index) * power
        power *= residual
    return scale * scalar * total


def _nodes(context, size):
    result = []
    for index in range(size):
        angle = context.pi * (2 * index + 1) / (4 * size)
        result.append((context.cos(angle), context.sin(angle), context.cos(2 * angle), context.sin(2 * angle)))
    return result


def _float_seed(order):
    phases = np.array([float(value) * 0.99 / 2 for value in _chebyshev_coefficients(order)])
    size = order + 1
    angles = np.pi * (2 * np.arange(size) + 1) / (4 * size)
    nodes = list(zip(np.cos(angles), np.sin(angles), np.cos(2 * angles), np.sin(2 * angles)))
    targets = np.array([0.99 * x * sum(math.comb(2 * j, j) / 4 ** j * (1 - x * x) ** j
                                     for j in range(order + 1)) for x, *_ in nodes])
    for _ in range(60):
        trig = list(zip(np.cos(2 * phases), np.sin(2 * phases)))
        evaluated = [_node_jacobian(trig, node) for node in nodes]
        residual = np.array([value for value, _ in evaluated]) - targets
        step = np.linalg.solve(np.array([row for _, row in evaluated]), residual)
        phases -= step
        if max(abs(step)) < 1e-13:
            return phases
    raise PhaseCertificationError("Double-precision phase initialization did not converge")


def _solve_phases(order, damping, seed=None):
    context = MPContext()
    context.dps = 120
    size = order + 1
    nodes = _nodes(context, size)
    base = [_target(context, node[0], order, context.mpf(1)) for node in nodes]
    if seed is None:
        phases = context.matrix([context.mpf(float(value)) for value in _float_seed(order)])
        final_exponent = max(2, math.ceil(-math.log10(float(damping))))
        exponents = list(range(2, final_exponent, 2))
        scales = [1 - context.mpf(10) ** (-exponent) for exponent in exponents]
    else:
        phases = context.matrix([context.mpf(value) for value in seed])
        scales = []
    scales.append(1 - context.mpf(damping.numerator) / damping.denominator)
    total_iterations = 0
    for scale in scales:
        targets = [scale * value for value in base]
        for _ in range(80):
            trig = [(context.cos(2 * value), context.sin(2 * value)) for value in phases]
            evaluated = [_node_jacobian(trig, node) for node in nodes]
            residual = context.matrix([value - target for (value, _), target in zip(evaluated, targets)])
            if context.norm(residual, context.inf) < max(context.mpf('1e-70'), (1 - scale) * context.mpf('1e-15')):
                break
            jacobian = context.matrix([row for _, row in evaluated])
            step = context.lu_solve(jacobian, residual)
            phases -= step
            total_iterations += 1
            if context.norm(step, context.inf) < context.mpf('1e-65'):
                break
        else:
            raise PhaseCertificationError("High-precision phase continuation did not converge")
    return [context.nstr(value, 110) for value in phases], total_iterations


def _raw_fraction(raw):
    sign, mantissa, exponent, _ = raw
    return Fraction((-1 if sign else 1) * int(mantissa)) * Fraction(2) ** int(exponent)


def _interval_abs_upper(value):
    return max(abs(_raw_fraction(value._mpi_[0])), abs(_raw_fraction(value._mpi_[1])))


def _iv_fraction(context, value):
    value = Fraction(value)
    return context.mpf(value.numerator) / context.mpf(value.denominator)


def _power_two_upper(value):
    value = Fraction(value)
    if not value:
        return Fraction(0)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    result = Fraction(2) ** exponent
    return 2 * result if result < value else result


def _root_certificate(order, damping, reduced_phases):
    precision = MPContext()
    precision.dps = 125
    size = order + 1
    phases = [precision.mpf(value) for value in reduced_phases]
    nodes = _nodes(precision, size)
    trig = [(precision.cos(2 * value), precision.sin(2 * value)) for value in phases]
    point_jacobian = precision.matrix([_node_jacobian(trig, node)[1] for node in nodes])
    inverse = point_jacobian ** -1
    inverse_strings = [[precision.nstr(inverse[row, column], 115) for column in range(size)] for row in range(size)]
    interval = MPIntervalContext()
    interval.dps = 110
    phases_iv = [_iv_fraction(interval, _fraction(value)) for value in reduced_phases]
    nodes_iv = _nodes(interval, size)
    trig_iv = [(interval.cos(2 * value), interval.sin(2 * value)) for value in phases_iv]
    scale = 1 - _iv_fraction(interval, damping)
    evaluated = [_node_jacobian(trig_iv, node) for node in nodes_iv]
    residual = [value - _target(interval, node[0], order, scale)
                for (value, _), node in zip(evaluated, nodes_iv)]
    jacobian = [row for _, row in evaluated]
    inverse_iv = [[_iv_fraction(interval, _fraction(value)) for value in row] for row in inverse_strings]
    beta, rho, inverse_norm = Fraction(0), Fraction(0), Fraction(0)
    for row in range(size):
        beta = max(beta, _interval_abs_upper(sum((inverse_iv[row][k] * residual[k] for k in range(size)), interval.mpf(0))))
        inverse_norm = max(inverse_norm, sum((_interval_abs_upper(value) for value in inverse_iv[row]), Fraction(0)))
        row_error = Fraction(0)
        for column in range(size):
            value = sum((inverse_iv[row][k] * jacobian[k][column] for k in range(size)), interval.mpf(0))
            row_error += _interval_abs_upper(value - int(row == column))
        rho = max(rho, row_error)
    beta, rho, inverse_norm = map(_power_two_upper, (beta, rho, inverse_norm))
    if rho >= Fraction(1, 2):
        raise PhaseCertificationError("Interval Jacobian inverse check failed")
    radius = max(Fraction(1, 2 ** 200), _power_two_upper(4 * beta / (1 - rho)))
    contraction = rho + 4 * size * size * inverse_norm * radius
    if not contraction < 1 or not beta + contraction * radius < radius:
        raise PhaseCertificationError("Interval Newton enclosure failed its contraction and self-map inequalities")
    return {
        "method": "INTERVAL_NEWTON_BANACH_EXACT_ODD_POLYNOMIAL",
        "interval_decimal_precision": 110,
        "nodes": "positive roots of T_(2n), n=K+1",
        "reduced_phase_radius": str(radius),
        "preconditioned_residual_upper": str(beta),
        "inverse_jacobian_residual_upper": str(rho),
        "inverse_jacobian_norm_upper": str(inverse_norm),
        "jacobian_lipschitz_coefficient": 4 * size * size,
        "contraction_upper": str(contraction),
        "self_map_verified": True,
        "exact_phase_root_enclosed": True,
    }


def _projected_phases(order, reduced_phases, proof):
    context = MPContext()
    context.dps = 120
    interval = MPIntervalContext()
    interval.dps = 110
    full = list(reversed(reduced_phases)) + list(reduced_phases)
    full_iv = [_iv_fraction(interval, _fraction(value)) for value in full]
    degree = 2 * order + 1
    angles_iv = [full_iv[0] + full_iv[-1] + interval.pi * (degree - 2) / 2]
    angles_iv += [value - interval.pi / 2 for value in full_iv[1:-1]]
    angles = [context.mpf(full[0]) + context.mpf(full[-1]) + context.pi * (degree - 2) / 2]
    angles += [context.mpf(value) - context.pi / 2 for value in full[1:-1]]
    radius = Fraction(proof["reduced_phase_radius"])
    result, error = [], Fraction(0)
    for index, (angle, enclosure) in enumerate(zip(angles, angles_iv)):
        turns = int(context.nint(angle / (2 * context.pi)))
        angle -= turns * 2 * context.pi
        enclosure -= turns * 2 * interval.pi
        spread = _iv_fraction(interval, radius * (2 if index == 0 else 1))
        enclosure += interval.mpf([-1, 1]) * spread
        represented = float(angle)
        error += _interval_abs_upper(enclosure - _iv_fraction(interval, Fraction.from_float(represented)))
        result.append(represented)
    return result, error


def _phase_plan_from_reduced(epsilon, reduced_phases, iterations=0):
    epsilon, order, damping, squared = _settings(epsilon)
    proof = _root_certificate(order, damping, reduced_phases)
    phases, phase_error = _projected_phases(order, reduced_phases, proof)
    filter_bound = _sqrt_upper(squared)
    phase_bound = _upper_float(phase_error)
    logical_bound = math.nextafter(filter_bound + phase_bound, math.inf)
    remaining_exact = Fraction.from_float(epsilon) - Fraction.from_float(logical_bound)
    if remaining_exact <= 0:
        raise PhaseCertificationError("Binary64 phase representation cannot meet the requested state error")
    remaining = float(remaining_exact)
    while Fraction.from_float(remaining) > remaining_exact:
        remaining = math.nextafter(remaining, 0)
    return {
        "format": "qnli.compact_qsvt.phase_plan.v1",
        "epsilon_hex": epsilon.hex(),
        "filter_order": order,
        "degree": 2 * order + 1,
        "damping": str(damping),
        "reduced_phases": reduced_phases,
        "projected_phases_hex": [value.hex() for value in phases],
        "filter_error_squared": str(squared),
        "filter_state_error_bound": filter_bound,
        "phase_error_bound": phase_bound,
        "logical_state_error_bound": logical_bound,
        "native_synthesis_error_allowance": remaining,
        "root_certificate": proof,
        "phase_finding_iterations": iterations,
        "phase_finding_reference": "https://arxiv.org/abs/2307.12468",
        "convention": "Rgood(phi0) A Rin(phi1) A-adjoint ... Rgood(phi_(d-1)) A",
    }


def generate_phase_plan(epsilon, seed=None):
    started = time.perf_counter()
    epsilon, order, damping, _ = _settings(epsilon)
    reduced, iterations = _solve_phases(order, damping, seed)
    plan = _phase_plan_from_reduced(epsilon, reduced, iterations)
    plan["generation_seconds"] = time.perf_counter() - started
    return plan


@lru_cache(maxsize=32)
def _verify_frozen(encoded):
    plan = json.loads(encoded)
    if plan.get("format") != "qnli.compact_qsvt.phase_plan.v1":
        raise PhaseCertificationError("Unsupported frozen phase-plan format")
    epsilon = float.fromhex(plan["epsilon_hex"])
    verified = _phase_plan_from_reduced(epsilon, plan["reduced_phases"], plan.get("phase_finding_iterations", 0))
    for key in ("filter_order", "degree", "damping", "projected_phases_hex", "filter_error_squared"):
        if verified[key] != plan.get(key):
            raise PhaseCertificationError(f"Frozen phase plan has inconsistent {key}")
    return verified


@lru_cache(maxsize=32)
def _default_plan(epsilon):
    key = hashlib.sha256(float(epsilon).hex().encode()).hexdigest()[:16]
    path = Path(__file__).with_name("phase_plans") / f"{key}.json"
    if path.exists():
        return _verify_frozen(path.read_text())
    return generate_phase_plan(epsilon)


def preparation_certificate(epsilon, phase_plan=None):
    epsilon, _, _, _ = _settings(epsilon)
    if phase_plan is None:
        plan = deepcopy(_default_plan(epsilon))
    else:
        encoded = json.dumps(phase_plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
        plan = deepcopy(_verify_frozen(encoded))
        if plan["epsilon_hex"] != epsilon.hex():
            raise PhaseCertificationError("Frozen phase plan uses a different requested accuracy")
    phases = [float.fromhex(value) for value in plan["projected_phases_hex"]]
    filter_bound, phase_bound = plan["filter_state_error_bound"], plan["phase_error_bound"]
    factor_exact = Fraction.from_float(plan["native_synthesis_error_allowance"]) / (2 * len(phases))
    factor_bound = float(factor_exact)
    while Fraction.from_float(factor_bound) > factor_exact:
        factor_bound = math.nextafter(factor_bound, 0)
    squared = Fraction(plan["filter_error_squared"])
    return {
        "backend": "compact_binomial_real_part_qsvt",
        "requested_state_error": epsilon,
        "filter_order": plan["filter_order"],
        "degree": plan["degree"],
        "base_preparation_calls": plan["degree"],
        "projected_phases": plan["degree"],
        "retained_real_part_qubits": 1,
        "retained_predicate_qubits": 1,
        "filter_error_squared_numerator": squared.numerator,
        "filter_error_squared_denominator": squared.denominator,
        "filter_state_error_bound": filter_bound,
        "floating_phase_error_bound": phase_bound,
        "logical_state_error_bound": plan["logical_state_error_bound"],
        "native_synthesis_error_allowance": plan["native_synthesis_error_allowance"],
        "native_rotation_factor_error": factor_bound,
        "direct_degree_141_phase_profile": len(phases) == 141,
        "constant_control_count": 2,
        "linear_active_flag_construction": True,
        "phase_plan": plan,
    }


def _inverse(e, begin, end):
    for instruction in reversed(list(e.qc.data[begin:end])):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)


def _active_flags(e, count, flags, nonempty):
    width = len(count)
    minus, borrow, suffix = e.alloc(width), e.alloc(max(0, width - 1)), e.alloc(width)
    begin = e.mark()
    for index, bit in enumerate(count):
        e.qc.cx(bit, minus[index])
        if index == 0:
            e.qc.x(minus[0])
        else:
            e.qc.cx(borrow[index - 1], minus[index])
        if index + 1 < width:
            e.qc.x(bit)
            if index == 0:
                e.qc.cx(bit, borrow[index])
            else:
                e.qc.ccx(borrow[index - 1], bit, borrow[index])
            e.qc.x(bit)
    e.qc.cx(minus[-1], suffix[-1])
    for index in reversed(range(width - 1)):
        e.qc.cx(minus[index], suffix[index])
        e.qc.cx(suffix[index + 1], suffix[index])
        e.qc.ccx(minus[index], suffix[index + 1], suffix[index])
    copied = e.mark()
    for source, target in zip(suffix, flags):
        e.qc.ccx(nonempty, source, target)
    _inverse(e, begin, copied)
    e.free(minus + borrow + suffix)


def prepare_offsets(e, count, offset, empty, epsilon, phase_plan=None):
    count, offset = list(count), list(offset)
    if not count or len(count) != len(offset) or len(set(count + offset + [empty])) != 2 * len(count) + 1:
        raise ValueError("Count, offset and empty must be disjoint registers with equal positive data widths")
    metadata = preparation_certificate(epsilon, phase_plan)
    flags = e.alloc(len(count))
    real_part, predicate = e.alloc_fresh(2)
    e.qc.x(empty)
    _active_flags(e, count, flags, empty)
    e.qc.h(real_part)
    phases = [float.fromhex(value) for value in metadata["phase_plan"]["projected_phases_hex"]]
    for index in reversed(range(len(phases))):
        for control, target in zip(flags, offset):
            controlled_h(e, control, target)
        good = index % 2 == 0
        if good:
            less_register(e, offset, count, predicate)
        else:
            equal_const(e, offset, 0, predicate)
        e.qc.cx(real_part, predicate)
        paired_rz(e, phases[index], predicate, pair_key=f"compact_qsvt:{index}")
        e.qc.cx(empty, predicate)
        paired_rz(e, phases[index], predicate, pair_key=f"compact_qsvt:{index}", inverse=True)
        e.qc.cx(empty, predicate)
        e.qc.cx(real_part, predicate)
        if good:
            less_register(e, offset, count, predicate)
        else:
            equal_const(e, offset, 0, predicate)
    e.qc.h(real_part)
    _active_flags(e, count, flags, empty)
    e.qc.x(empty)
    e.free(flags)
    metadata["retained_qubits"] = [real_part, predicate]
    metadata["active_flag_qubits_cleaned"] = len(count)
    return metadata, [real_part, predicate]
