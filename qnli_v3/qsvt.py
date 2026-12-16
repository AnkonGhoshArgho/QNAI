from fractions import Fraction
from functools import lru_cache
import math

from .primitives import controlled_h, equal_const, less_const, less_register, paired_rz


PHASES = (-math.pi / 3, -5 * math.pi / 6, -5 * math.pi / 6)


@lru_cache(maxsize=1)
def _phase_rounding_errors():
    def arctangent_interval(denominator):
        value = sum((Fraction((-1) ** term, (2 * term + 1) * denominator ** (2 * term + 1))
                     for term in range(32)), Fraction(0))
        return value, value + Fraction(1, 65 * denominator ** 65)

    fifth_low, fifth_high = arctangent_interval(5)
    other_low, other_high = arctangent_interval(239)
    pi_low, pi_high = 16 * fifth_low - 4 * other_high, 16 * fifth_high - 4 * other_low
    errors = []
    for phase, scale in zip(PHASES, [Fraction(-1, 3), Fraction(-5, 6), Fraction(-5, 6)]):
        low, high = scale * pi_high, scale * pi_low
        actual = Fraction.from_float(phase)
        errors.append(max(abs(actual - low), abs(actual - high)))
    return tuple(errors)


def _recursive_certificate(epsilon, maximum_levels=8):
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be a finite real number between zero and one")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be a finite real number between zero and one")
    if isinstance(maximum_levels, bool) or not isinstance(maximum_levels, int) or maximum_levels < 1:
        raise ValueError("maximum_levels must be a positive integer")
    requested = Fraction.from_float(epsilon)
    deficit = Fraction(3, 10)
    for levels in range(1, maximum_levels + 1):
        deficit = Fraction(3, 2) * deficit * deficit
        filter_squared = 2 * deficit
        base_calls = 3 ** levels
        projected_phases = 3 * (base_calls - 1) // 2
        angle_error = ((base_calls - 1) // 2) * sum(_phase_rounding_errors(), Fraction(0))
        if filter_squared > (requested / 2) ** 2:
            continue
        filter_bound = math.nextafter(math.sqrt(float(filter_squared)), math.inf)
        while Fraction.from_float(filter_bound) ** 2 < filter_squared:
            filter_bound = math.nextafter(filter_bound, math.inf)
        phase_bound = float(angle_error)
        if Fraction.from_float(phase_bound) < angle_error:
            phase_bound = math.nextafter(phase_bound, math.inf)
        remaining_exact = requested - Fraction.from_float(filter_bound) - Fraction.from_float(phase_bound)
        if remaining_exact <= requested / 4:
            continue
        remaining = float(remaining_exact)
        if Fraction.from_float(remaining) > remaining_exact:
            remaining = math.nextafter(remaining, 0.0)
        factor_exact = Fraction.from_float(remaining) / (2 * projected_phases)
        factor_bound = float(factor_exact)
        if Fraction.from_float(factor_bound) > factor_exact:
            factor_bound = math.nextafter(factor_bound, 0.0)
        return {
            "backend": "recursive_cubic_real_part_qsvt",
            "requested_state_error": epsilon,
            "levels": levels,
            "base_preparation_calls": base_calls,
            "projected_phases": projected_phases,
            "retained_real_part_qubits": levels,
            "retained_predicate_qubits": 1,
            "filter_error_squared_numerator": filter_squared.numerator,
            "filter_error_squared_denominator": filter_squared.denominator,
            "filter_state_error_bound": filter_bound,
            "floating_phase_error_bound": phase_bound,
            "floating_phase_bound_method": "Exact rational Machin pi enclosure and alternating arctangent remainders",
            "logical_state_error_bound": math.nextafter(filter_bound + phase_bound, math.inf),
            "native_synthesis_error_allowance": remaining,
            "native_rotation_factor_error": factor_bound,
            "phase_convention": "exp(i*phi*(2*projector-I)); coherent plus/minus real-part lift",
            "direct_degree_141_phase_profile": False,
        }
    raise ValueError("epsilon cannot be certified with the configured recursive-level and floating-angle limits")


def _prepare_recursive_offsets(e, count, offset, empty, epsilon):
    count, offset = list(count), list(offset)
    if not count or len(count) != len(offset):
        raise ValueError("count and offset must have the same positive width")
    if len(set(count + offset + [empty])) != 2 * len(count) + 1:
        raise ValueError("count, offset, and empty registers must be disjoint")
    metadata = _recursive_certificate(epsilon)
    width = len(count)

    def allocate(size, name, fresh=False):
        suffix = 0
        candidate = name
        while candidate in e.registers:
            suffix += 1
            candidate = f"{name}_{suffix}"
        return (e.alloc_fresh if fresh else e.alloc)(size, candidate)

    flags = allocate(width, "range_active_flags")
    real_part = allocate(metadata["levels"], "range_real_part", fresh=True)
    predicate = allocate(1, "range_phase_predicate", fresh=True)[0]

    def active_flags():
        for bit, target in enumerate(flags):
            e.qc.x(target)
            less_const(e, count, (1 << bit) + 1, target)

    def base_preparation():
        for control, target in zip(flags, offset):
            controlled_h(e, control, target)

    def predicate_xor(good, earlier):
        for bit in earlier:
            e.qc.x(bit)
        if good:
            less_register(e, offset, count, predicate, controls=earlier)
        else:
            equal_const(e, offset, 0, predicate, controls=earlier)
        for bit in reversed(earlier):
            e.qc.x(bit)

    def projected_phase(phi, good, earlier, sign, inverse):
        predicate_xor(good, earlier)
        e.qc.cx(sign, predicate)
        if inverse:
            e.qc.cx(empty, predicate)
        paired_rz(e, phi, predicate, pair_key=f"qsvt:{phi.hex()}")
        e.qc.cx(empty, predicate)
        paired_rz(e, phi, predicate, pair_key=f"qsvt:{phi.hex()}", inverse=True)
        if not inverse:
            e.qc.cx(empty, predicate)
        e.qc.cx(sign, predicate)
        predicate_xor(good, earlier)

    def transformed(level, inverse=False):
        if level == 0:
            base_preparation()
            return
        sign = real_part[level - 1]
        earlier = real_part[:level - 1]
        e.qc.h(sign)
        if not inverse:
            transformed(level - 1)
            projected_phase(PHASES[2], True, earlier, sign, False)
            transformed(level - 1, True)
            projected_phase(PHASES[1], False, earlier, sign, False)
            transformed(level - 1)
            projected_phase(PHASES[0], True, earlier, sign, False)
        else:
            projected_phase(PHASES[0], True, earlier, sign, True)
            transformed(level - 1, True)
            projected_phase(PHASES[1], False, earlier, sign, True)
            transformed(level - 1)
            projected_phase(PHASES[2], True, earlier, sign, True)
            transformed(level - 1, True)
        e.qc.h(sign)

    active_flags()
    e.qc.x(empty)
    transformed(metadata["levels"])
    e.qc.x(empty)
    active_flags()
    e.free(flags)
    metadata["retained_qubits"] = list(real_part) + [predicate]
    metadata["active_flag_qubits_cleaned"] = width
    return metadata, list(real_part) + [predicate]


def preparation_certificate(epsilon, maximum_levels=8, backend="compact", phase_plan=None):
    if backend == "compact":
        from .compact_qsvt import preparation_certificate as compact_certificate
        return compact_certificate(epsilon, phase_plan=phase_plan)
    if backend == "recursive":
        if phase_plan is not None:
            raise ValueError("The recursive backend does not consume a compact phase plan")
        return _recursive_certificate(epsilon, maximum_levels)
    raise ValueError("Unsupported QSVT preparation backend")


def prepare_offsets(e, count, offset, empty, epsilon, backend="compact", phase_plan=None):
    if backend == "compact":
        from .compact_qsvt import prepare_offsets as compact_prepare
        return compact_prepare(e, count, offset, empty, epsilon, phase_plan=phase_plan)
    if backend == "recursive":
        if phase_plan is not None:
            raise ValueError("The recursive backend does not consume a compact phase plan")
        return _prepare_recursive_offsets(e, count, offset, empty, epsilon)
    raise ValueError("Unsupported QSVT preparation backend")
