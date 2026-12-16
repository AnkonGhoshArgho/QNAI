from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from functools import lru_cache
import math

from .primitives import controlled_h, equal_const, mcx, paired_rz


class Interval:
    def __init__(self, low, high=None):
        self.low = low if isinstance(low, Decimal) else Decimal(low)
        self.high = self.low if high is None else high if isinstance(high, Decimal) else Decimal(high)

    @staticmethod
    def cast(value):
        return value if isinstance(value, Interval) else Interval(value)

    def __add__(self, other):
        other = self.cast(other)
        with localcontext() as ctx:
            ctx.prec = 100
            ctx.rounding = ROUND_FLOOR
            low = self.low + other.low
            ctx.rounding = ROUND_CEILING
            high = self.high + other.high
        return Interval(low, high)

    __radd__ = __add__

    def __neg__(self):
        return Interval(self.high.copy_negate(), self.low.copy_negate())

    def __sub__(self, other):
        return self + -self.cast(other)

    def __mul__(self, other):
        other = self.cast(other)
        with localcontext() as ctx:
            ctx.prec = 100
            ctx.rounding = ROUND_FLOOR
            low = min(a * b for a in (self.low, self.high) for b in (other.low, other.high))
            ctx.rounding = ROUND_CEILING
            high = max(a * b for a in (self.low, self.high) for b in (other.low, other.high))
        return Interval(low, high)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.cast(other)
        if other.low <= 0 <= other.high:
            raise ValueError("Interval denominator contains zero")
        with localcontext() as ctx:
            ctx.prec = 100
            ctx.rounding = ROUND_FLOOR
            low = Decimal(1) / other.high
            ctx.rounding = ROUND_CEILING
            high = Decimal(1) / other.low
        return self * Interval(low, high)

    def sqrt(self):
        if self.low < 0:
            raise ValueError("Negative interval square root")
        with localcontext() as ctx:
            ctx.prec = 100
            low = ctx.next_minus(self.low.sqrt()) if self.low else Decimal(0)
            high = ctx.next_plus(self.high.sqrt()) if self.high else Decimal(0)
        return Interval(low, high)


def _atan_positive(value):
    scale = 1
    while value.high > Decimal("0.2"):
        value = value / (1 + (1 + value * value).sqrt())
        scale *= 2
        if scale > 1 << 24:
            raise ValueError("Angle range reduction exceeds its work limit")
    square, power, total = value * value, value, Interval(0)
    for j in range(1200):
        term = power / (2 * j + 1)
        total = total + term if j % 2 == 0 else total - term
        power = power * square
        remainder = (power / (2 * j + 3)).high
        if remainder < Decimal("1e-95"):
            return scale * (total + Interval(remainder.copy_negate(), remainder))
    raise ValueError("Angle interval series exceeds its work limit")


@lru_cache(maxsize=8192)
def prefix_angle(numerator, denominator):
    if not 0 < numerator <= denominator:
        raise ValueError("Angle ratio must satisfy 0 < numerator <= denominator")
    if numerator == denominator:
        return 0.0, 0.0
    target = -2 * _atan_positive((Interval(denominator - numerator) / numerator).sqrt())
    with localcontext() as ctx:
        ctx.prec = 100
        angle = float((target.low + target.high) / 2)
        actual = Decimal.from_float(angle)
        ctx.rounding = ROUND_FLOOR
        low_distance = actual - target.high
        ctx.rounding = ROUND_CEILING
        high_distance = actual - target.low
        bound = max(low_distance.copy_abs(), high_distance.copy_abs())
    result = float(bound)
    if Decimal.from_float(result) < bound:
        result = math.nextafter(result, math.inf)
    return angle, result


def _controlled_ry(e, controls, target, angle):
    guard = e.alloc(1)[0]
    mcx(e, controls, guard)
    e.qc.sdg(target)
    e.qc.h(target)
    paired_rz(e, angle / 2, target, pair_key=f"calibrated:{angle.hex()}")
    e.qc.cx(guard, target)
    paired_rz(e, angle / 2, target, pair_key=f"calibrated:{angle.hex()}", inverse=True)
    e.qc.cx(guard, target)
    e.qc.h(target)
    e.qc.s(target)
    mcx(e, controls, guard)
    e.free([guard])


def _controlled_h(e, controls, target):
    flag = e.alloc(1)[0]
    mcx(e, controls, flag)
    controlled_h(e, flag, target)
    mcx(e, controls, flag)
    e.free([flag])


def _prefix(e, bits, length, selector):
    if length & (length - 1) == 0:
        for bit in bits[:length.bit_length() - 1]:
            controlled_h(e, selector, bit)
        return 0.0
    positions = [j for j in range(len(bits)) if length >> j & 1]
    for j in positions[1:]:
        e.qc.cx(selector, bits[j])
    for j in range(positions[0]):
        controlled_h(e, selector, bits[j])
    angle, error = prefix_angle(1 << positions[0], length)
    _controlled_ry(e, [selector], bits[positions[1]], angle)
    error_sum = error / 2
    for j in range(positions[0], positions[1]):
        e.qc.x(bits[positions[1]])
        _controlled_h(e, [selector, bits[positions[1]]], bits[j])
        e.qc.x(bits[positions[1]])
    accumulated = 1 << positions[0]
    for i in range(1, len(positions) - 1):
        angle, error = prefix_angle(1 << positions[i], length - accumulated)
        e.qc.x(bits[positions[i]])
        _controlled_ry(e, [selector, bits[positions[i]]], bits[positions[i + 1]], angle)
        e.qc.x(bits[positions[i]])
        error_sum = math.nextafter(error_sum + error / 2, math.inf)
        for j in range(positions[i], positions[i + 1]):
            e.qc.x(bits[positions[i + 1]])
            _controlled_h(e, [selector, bits[positions[i + 1]]], bits[j])
            e.qc.x(bits[positions[i + 1]])
        accumulated += 1 << positions[i]
    return error_sum


def prepare_offsets_calibrated(e, count, offset, empty, epsilon, maximum_count):
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be strictly between zero and one")
    if len(count) != len(offset) or not 0 <= maximum_count < 1 << len(count):
        raise ValueError("Invalid count domain for calibrated range preparation")
    if len(set(list(count) + list(offset) + [empty])) != 2 * len(count) + 1:
        raise ValueError("Calibrated preparation registers must be disjoint")
    selector = e.alloc(1)[0]
    angle_bound = 0.0
    before = e.mark()
    for length in range(1, maximum_count + 1):
        equal_const(e, count, length, selector)
        angle_bound = max(angle_bound, _prefix(e, offset, length, selector))
        equal_const(e, count, length, selector)
    e.free([selector])
    logical = math.nextafter(angle_bound, math.inf) if angle_bound else 0.0
    if logical >= epsilon:
        raise ValueError("Calibrated logical angle error exceeds the requested accuracy")
    remaining = math.nextafter(epsilon - logical, 0)
    return {
        "backend": "legacy_length_selector_prefix",
        "requested_state_error": epsilon,
        "logical_state_error_bound": logical,
        "filter_state_error_bound": 0.0,
        "floating_phase_error_bound": logical,
        "native_synthesis_error_allowance": remaining,
        "length_branches": maximum_count,
        "forward_gates": len(e.qc.data) - before,
        "calibration": "OFFLINE_DIRECTED_INTERVAL_PREFIX_ANGLES",
        "quantum_angle_arithmetic": "NONE_IN_THIS_LEGACY_IMPLEMENTATION",
        "retained_qubits": [],
        "retained_real_part_qubits": 0,
        "retained_predicate_qubits": 0,
    }, []
