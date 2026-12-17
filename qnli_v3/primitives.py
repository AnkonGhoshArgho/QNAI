from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate


class EmissionLimit(RuntimeError):
    pass


_EMISSION_LIMITS = ContextVar("qnli_emission_limits", default=(None, None))


@contextmanager
def emission_limits(max_qubits=None, max_gates=None):
    for value in (max_qubits, max_gates):
        if value is not None and (not isinstance(value, Integral) or isinstance(value, bool) or value < 1):
            raise ValueError("Emission caps must be positive integers or None")
    previous = _EMISSION_LIMITS.get()
    limits = tuple(old if new is None else new if old is None else min(old, new)
                   for old, new in zip(previous, (max_qubits, max_gates)))
    token = _EMISSION_LIMITS.set(limits)
    try:
        yield
    finally:
        _EMISSION_LIMITS.reset(token)


class _CappedCircuit(QuantumCircuit):
    def __init__(self, *args, emission_gate_cap=None, **kwargs):
        self._emission_gate_cap = emission_gate_cap
        super().__init__(*args, **kwargs)

    def _append(self, instruction, qargs=(), cargs=(), *, _standard_gate=False):
        if self._emission_gate_cap is not None and len(self.data) >= self._emission_gate_cap:
            raise EmissionLimit("Logical gate emission cap exceeded")
        return super()._append(instruction, qargs, cargs, _standard_gate=_standard_gate)


class Emitter:
    def __init__(self, name="qnli"):
        self._qubit_cap, gate_cap = _EMISSION_LIMITS.get()
        self.qc = _CappedCircuit(name=name, emission_gate_cap=gate_cap)
        self._available = set()
        self._allocated = set()
        self._allocation_serial = 0
        self.registers = {}
        self.peak_live = 0

    def alloc(self, width, name=None):
        if not isinstance(width, Integral) or isinstance(width, bool) or width < 0:
            raise ValueError("Allocation width must be a nonnegative integer")
        if name is not None and name in self.registers:
            raise ValueError(f"Register name already allocated: {name}")
        width = int(width)
        bits = sorted(self._available)[:width]
        missing = width - len(bits)
        if self._qubit_cap is not None and self.qc.num_qubits + missing > self._qubit_cap:
            raise EmissionLimit("Physical qubit emission cap exceeded")
        self._available.difference_update(bits)
        if missing:
            start = self.qc.num_qubits
            self.qc.add_register(QuantumRegister(missing, f"a{self._allocation_serial}"))
            self._allocation_serial += 1
            bits.extend(range(start, start + missing))
        self._allocated.update(bits)
        self.peak_live = max(self.peak_live, len(self._allocated))
        if name is not None:
            self.registers[name] = tuple(bits)
        return bits

    def alloc_fresh(self, width, name=None):
        if not isinstance(width, Integral) or isinstance(width, bool) or width < 0:
            raise ValueError("Allocation width must be a nonnegative integer")
        if name is not None and name in self.registers:
            raise ValueError(f"Register name already allocated: {name}")
        width = int(width)
        if self._qubit_cap is not None and self.qc.num_qubits + width > self._qubit_cap:
            raise EmissionLimit("Physical qubit emission cap exceeded")
        bits = list(range(self.qc.num_qubits, self.qc.num_qubits + width))
        if width:
            self.qc.add_register(QuantumRegister(width, f"a{self._allocation_serial}"))
            self._allocation_serial += 1
        self._allocated.update(bits)
        self.peak_live = max(self.peak_live, len(self._allocated))
        if name is not None:
            self.registers[name] = tuple(bits)
        return bits

    def free(self, bits):
        bits = list(bits)
        if len(set(bits)) != len(bits) or any(bit not in self._allocated for bit in bits):
            raise ValueError("Only distinct allocated qubits can be released")
        self._allocated.difference_update(bits)
        self._available.update(bits)

    def mark(self):
        return len(self.qc.data)

    def uncompute(self, mark):
        if not isinstance(mark, Integral) or not 0 <= mark <= len(self.qc.data):
            raise ValueError("Invalid circuit mark")
        suffix = list(self.qc.data[int(mark):])
        end = len(self.qc.data)
        for instruction in reversed(suffix):
            self.qc.append(instruction.operation.inverse(), instruction.qubits)
        if hasattr(self, "memory_events"):
            from .memory import inverse_events
            inverse_events(self, int(mark), end, end)


class PairedRZGate(Gate):
    def __init__(self, angle, inverse=False, pair_key=None):
        if not math.isfinite(float(angle)):
            raise ValueError("Rotation angle must be finite")
        self.paired_inverse = bool(inverse)
        self.pair_key = pair_key
        super().__init__("paired_rz_dg" if inverse else "paired_rz", 1, [float(angle)], label=pair_key)

    def _define(self):
        circuit = QuantumCircuit(1)
        circuit.rz(-self.params[0] if self.paired_inverse else self.params[0], 0)
        self.definition = circuit

    def inverse(self, annotated=False):
        return PairedRZGate(self.params[0], not self.paired_inverse, self.pair_key)


def paired_rz(e, angle, target, pair_key=None, inverse=False):
    e.qc.append(PairedRZGate(angle, inverse=inverse, pair_key=pair_key), [target])


def mcx(e, controls, target):
    controls = list(controls)
    if len(set(controls)) != len(controls) or target in controls:
        raise ValueError("Control and target qubits must be distinct")
    size = len(controls)
    if size == 0:
        e.qc.x(target)
    elif size == 1:
        e.qc.cx(controls[0], target)
    elif size == 2:
        e.qc.ccx(controls[0], controls[1], target)
    else:
        work = e.alloc(size - 2)
        e.qc.ccx(controls[0], controls[1], work[0])
        for index in range(2, size - 1):
            e.qc.ccx(controls[index], work[index - 2], work[index - 1])
        e.qc.ccx(controls[-1], work[-1], target)
        for index in reversed(range(2, size - 1)):
            e.qc.ccx(controls[index], work[index - 2], work[index - 1])
        e.qc.ccx(controls[0], controls[1], work[0])
        e.free(work)


def equal_const(e, bits, value, target, controls=()):
    bits = list(bits)
    if value < 0 or value >= 1 << len(bits):
        return
    zero = [bit for index, bit in enumerate(bits) if not (int(value) >> index) & 1]
    for bit in zero:
        e.qc.x(bit)
    mcx(e, list(controls) + bits, target)
    for bit in reversed(zero):
        e.qc.x(bit)


def less_const(e, bits, value, target, controls=()):
    bits, controls = list(bits), list(controls)
    if value <= 0:
        return
    if value >= 1 << len(bits):
        mcx(e, controls, target)
        return
    borrow = e.alloc(len(bits))
    mark = e.mark()
    for index, bit in enumerate(bits):
        if index == 0:
            if int(value) & 1:
                e.qc.x(borrow[0])
                e.qc.cx(bit, borrow[0])
        elif (int(value) >> index) & 1:
            e.qc.x(borrow[index])
            e.qc.x(borrow[index - 1])
            e.qc.ccx(bit, borrow[index - 1], borrow[index])
            e.qc.x(borrow[index - 1])
        else:
            e.qc.x(bit)
            e.qc.ccx(bit, borrow[index - 1], borrow[index])
            e.qc.x(bit)
    computation = list(e.qc.data[mark:])
    mcx(e, controls + [borrow[-1]], target)
    for instruction in reversed(computation):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)
    e.free(borrow)


def less_register(e, left, right, target, controls=()):
    left, right, controls = list(left), list(right), list(controls)
    if len(left) != len(right) or set(left) & set(right):
        raise ValueError("Comparands must be disjoint equal-width registers")
    if not left:
        return
    borrow = e.alloc(len(left))
    mark = e.mark()
    for index, (a, b) in enumerate(zip(left, right)):
        e.qc.x(a)
        e.qc.ccx(a, b, borrow[index])
        if index:
            e.qc.cx(b, a)
            e.qc.ccx(a, borrow[index - 1], borrow[index])
            e.qc.cx(b, a)
        e.qc.x(a)
    computation = list(e.qc.data[mark:])
    mcx(e, controls + [borrow[-1]], target)
    for instruction in reversed(computation):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)
    e.free(borrow)


def add_const(e, bits, value, controls=()):
    bits, controls = list(bits), list(controls)
    if set(bits) & set(controls):
        raise ValueError("Addition controls must be outside its target register")
    value = int(value) % (1 << len(bits))
    for index in range(len(bits)):
        if not (value >> index) & 1:
            continue
        for higher in reversed(range(index + 1, len(bits))):
            mcx(e, controls + bits[index:higher], bits[higher])
        mcx(e, controls, bits[index])


def add_register(e, source, target, controls=()):
    source, target, controls = list(source), list(target), list(controls)
    if set(source) & set(target) or set(controls) & set(source + target):
        raise ValueError("Addition registers and controls must be disjoint")
    if not source or not target:
        return
    width = len(target)
    padding = e.alloc(max(0, width - len(source)))
    source = source[:width] + padding
    if width == 1:
        mcx(e, controls + [source[0]], target[0])
        e.free(padding)
        return
    helper = e.alloc(1)[0]
    for index in range(width - 1):
        carry = source[index - 1] if index else helper
        mcx(e, controls + [source[index]], target[index])
        mcx(e, controls + [source[index]], carry)
        mcx(e, controls + [carry, target[index]], source[index])
    mcx(e, controls + [source[-1]], target[-1])
    mcx(e, controls + [source[-2]], target[-1])
    for index in reversed(range(width - 1)):
        carry = source[index - 1] if index else helper
        mcx(e, controls + [carry, target[index]], source[index])
        mcx(e, controls + [source[index]], carry)
        mcx(e, controls + [carry], target[index])
    e.free(padding + [helper])


def multiply_accumulate(e, source, coefficient, target):
    source, coefficient, target = list(source), list(coefficient), list(target)
    registers = source + coefficient + target
    if len(set(registers)) != len(registers):
        raise ValueError("Multiplication registers must be disjoint and contain distinct wires")
    for index, bit in enumerate(coefficient[:len(target)]):
        add_register(e, source, target[index:], controls=[bit])


def affine_accumulate(e, source, target, a, b, controls=()):
    source, target, controls = list(source), list(target), list(controls)
    if set(source) & set(target) or set(controls) & set(source + target):
        raise ValueError("Affine registers and controls must be disjoint")
    add_const(e, target, int(b), controls)
    for index, bit in enumerate(source):
        add_const(e, target, int(a) << index, controls + [bit])


def sparse_qrom(e, address, target, rows):
    address, target = list(address), list(target)
    if set(address) & set(target):
        raise ValueError("QROM address and target must be disjoint")
    normalized = {}
    for index, value in rows.items():
        if not isinstance(index, Integral) or not isinstance(value, Integral):
            raise ValueError("QROM rows must contain integer addresses and words")
        index, value = int(index), int(value)
        if not 0 <= index < 1 << len(address) or not 0 <= value < 1 << len(target):
            raise ValueError("QROM row exceeds the address or target width")
        if value:
            normalized[index] = value
    if not normalized:
        return
    flags = e.alloc(len(address))

    def visit(items, depth, parent):
        if depth == len(address):
            value = next(iter(items.values()))
            for index, bit in enumerate(target):
                if (value >> index) & 1:
                    mcx(e, [] if parent is None else [parent], bit)
            return
        selector = address[len(address) - depth - 1]
        flag = flags[depth]
        for digit in (0, 1):
            selected = {index: value for index, value in items.items()
                        if ((index >> (len(address) - depth - 1)) & 1) == digit}
            if not selected:
                continue
            if digit == 0:
                e.qc.x(selector)
            mcx(e, [selector] if parent is None else [parent, selector], flag)
            if digit == 0:
                e.qc.x(selector)
            visit(selected, depth + 1, flag)
            if digit == 0:
                e.qc.x(selector)
            mcx(e, [selector] if parent is None else [parent, selector], flag)
            if digit == 0:
                e.qc.x(selector)

    visit(normalized, 0, None)
    e.free(flags)


def controlled_h(e, control, target):
    e.qc.sdg(target)
    e.qc.h(target)
    e.qc.tdg(target)
    e.qc.h(target)
    e.qc.s(target)
    e.qc.h(target)
    e.qc.cx(control, target)
    e.qc.h(target)
    e.qc.sdg(target)
    e.qc.h(target)
    e.qc.t(target)
    e.qc.h(target)
    e.qc.s(target)
