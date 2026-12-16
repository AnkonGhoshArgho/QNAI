from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import inspect
import math
from numbers import Integral
import time
from unittest.mock import patch

from qnli_v3 import calibrated, circuits, compact_qsvt, memory, primitives, qsvt, shared, traversal
from qnli_v3.resources import NATIVE_BASIS, _ccx_template, _rotation


_PHASE = ContextVar("qnai_count_phase", default="interface_and_arithmetic")
_ACTIVE = ContextVar("qnai_count_backend", default=False)
_INVERSE = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t",
            "paired_rz": "paired_rz_dg", "paired_rz_dg": "paired_rz"}


def _inverted(counts):
    return Counter({_INVERSE.get(name, name): value for name, value in counts.items()})


def _mcx_counts(size):
    return Counter({"x" if size == 0 else "cx" if size == 1 else "ccx":
                    1 if size <= 2 else 2 * size - 3})


@dataclass(frozen=True)
class Block:
    kind: str
    payload: tuple
    counts: Counter
    phase: str
    adjoint: bool = False

    @property
    def operation(self):
        return self

    @property
    def name(self):
        return self.kind

    @property
    def qubits(self):
        return ()

    @property
    def size(self):
        return self.counts.total()

    def inverse(self):
        counts = self.counts if self.kind in ("mcx", "qrom", "add") else _inverted(self.counts)
        return replace(self, counts=counts, adjoint=not self.adjoint)

    def gates(self):
        if self.kind == "gate":
            name, bits, angle = self.payload
            if self.adjoint:
                name = _INVERSE.get(name, name)
                if name == "rz":
                    angle = -angle
            yield name, bits, angle
        elif self.kind == "mcx":
            yield from _mcx_gates(*self.payload)
        elif self.kind == "add":
            bits, value, controls, work = self.payload
            indices = [index for index in range(len(bits)) if value >> index & 1]
            if self.adjoint:
                indices.reverse()
            for index in indices:
                targets = list(reversed(range(index + 1, len(bits)))) + [index]
                if self.adjoint:
                    targets.reverse()
                for higher in targets:
                    selectors = controls + bits[index:higher] if higher > index else controls
                    yield from _mcx_gates(selectors, bits[higher], work)
        elif self.kind == "qrom":
            address, target, rows, flags = self.payload

            def visit(items, depth, parent):
                if depth == len(address):
                    value = items[0][1]
                    for index, bit in enumerate(target):
                        if value >> index & 1:
                            yield ("x", (bit,), None) if parent is None else ("cx", (parent, bit), None)
                    return
                selector, flag = address[-depth - 1], flags[depth]
                for digit in (0, 1):
                    selected = tuple((index, value) for index, value in items
                                     if index >> (len(address) - depth - 1) & 1 == digit)
                    if not selected:
                        continue
                    toggle = ("x", (selector,), None)
                    gate = ("cx", (selector, flag), None) if parent is None else ("ccx", (parent, selector, flag), None)
                    if digit == 0:
                        yield toggle
                    yield gate
                    if digit == 0:
                        yield toggle
                    yield from visit(selected, depth + 1, flag)
                    if digit == 0:
                        yield toggle
                    yield gate
                    if digit == 0:
                        yield toggle

            if self.adjoint:
                yield from reversed(list(visit(rows, 0, None)))
            else:
                yield from visit(rows, 0, None)
        else:
            raise ValueError(f"Unsupported symbolic block: {self.kind}")


def _mcx_gates(controls, target, work):
    size = len(controls)
    if size <= 2:
        yield ("x" if size == 0 else "cx" if size == 1 else "ccx", (*controls, target), None)
        return
    yield "ccx", (controls[0], controls[1], work[0]), None
    for index in range(2, size - 1):
        yield "ccx", (controls[index], work[index - 2], work[index - 1]), None
    yield "ccx", (controls[-1], work[size - 3], target), None
    for index in reversed(range(2, size - 1)):
        yield "ccx", (controls[index], work[index - 2], work[index - 1]), None
    yield "ccx", (controls[0], controls[1], work[0]), None


class Slice:
    def __init__(self, blocks):
        self.blocks = tuple(blocks)

    def __iter__(self):
        return iter(self.blocks)

    def __reversed__(self):
        return reversed(self.blocks)


class Tape:
    def __init__(self):
        self.blocks, self.ends = [], []

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def append(self, block):
        if block.size:
            self.ends.append(len(self) + block.size)
            self.blocks.append(block)

    def boundary(self, position):
        if position == 0:
            return 0
        index = bisect_left(self.ends, position)
        if index == len(self.ends) or self.ends[index] != position:
            raise ValueError("Symbolic slicing must use an emitted block boundary")
        return index + 1

    def __getitem__(self, item):
        if not isinstance(item, slice) or item.step not in (None, 1):
            raise ValueError("Symbolic tapes support contiguous marked slices only")
        start, stop = item.start or 0, len(self) if item.stop is None else item.stop
        return Slice(self.blocks[self.boundary(start):self.boundary(stop)])

    def __delitem__(self, item):
        if not isinstance(item, slice) or item.stop is not None or item.step is not None:
            raise ValueError("Only a marked suffix can be removed")
        index = self.boundary(item.start or 0)
        del self.blocks[index:]
        del self.ends[index:]

    def __iter__(self):
        return iter(self.blocks)

    def counts(self, start=0, stop=None):
        result = Counter()
        for block in self[start:stop]:
            result.update(block.counts)
        return result


class CountCircuit:
    def __init__(self, name="count", emission_gate_cap=None):
        self.name, self.num_qubits, self.global_phase = name, 0, 0.0
        self.data = Tape()

    def add_register(self, register):
        self.num_qubits += len(register)

    def append(self, operation, qubits):
        if isinstance(operation, Block):
            self.data.append(operation)
        else:
            params = operation.params
            self.gate(operation.name, qubits, float(params[0]) if params else None)

    def gate(self, name, bits, angle=None):
        if name not in set(NATIVE_BASIS) | {"ccx", "rz", "paired_rz", "paired_rz_dg"}:
            raise ValueError(f"Unsupported count-only gate: {name}")
        self.data.append(Block("gate", (name, tuple(bits), angle), Counter({name: 1}), _PHASE.get()))

    def count_ops(self):
        return self.data.counts()

    def __getattr__(self, name):
        if name in set(NATIVE_BASIS) | {"ccx"}:
            return lambda *bits: self.gate(name, bits)
        if name == "rz":
            return lambda angle, bit: self.gate(name, [bit], float(angle))
        raise AttributeError(name)


def _list(value=()):
    return value if isinstance(value, Slice) else list(value)


def _count_mcx(e, controls, target):
    controls = tuple(controls)
    if len(set(controls)) != len(controls) or target in controls:
        raise ValueError("Control and target qubits must be distinct")
    work = tuple(e.alloc(max(0, len(controls) - 2)))
    e.qc.data.append(Block("mcx", (controls, target, work), _mcx_counts(len(controls)), _PHASE.get()))
    e.free(work)


def _count_add(e, bits, value, controls=()):
    bits, controls = tuple(bits), tuple(controls)
    if set(bits) & set(controls):
        raise ValueError("Addition controls must be outside its target register")
    value = int(value) % (1 << len(bits))
    if not value:
        return
    counts, maximum = Counter(), 0
    for index in range(len(bits)):
        if not (value >> index & 1):
            continue
        low, high = len(controls), len(controls) + len(bits) - index - 1
        counts["x"] += int(low == 0)
        counts["cx"] += int(low <= 1 <= high)
        first = max(2, low)
        if high >= first:
            counts["ccx"] += (high - first + 1) * (first + high - 3)
        maximum = max(maximum, high - 2)
    work = tuple(e.alloc(maximum))
    phase = _PHASE.get()
    caller = inspect.currentframe().f_back
    if caller.f_code.co_name == "shared_frontier_rank" and "numerator_start" in caller.f_locals and "numerator_end" not in caller.f_locals:
        phase = "prediction"
    e.qc.data.append(Block("add", (bits, value, controls, work), +counts, phase))
    e.free(work)


def _count_qrom(e, address, target, rows):
    address, target = tuple(address), tuple(target)
    if set(address) & set(target):
        raise ValueError("QROM address and target must be disjoint")
    if any(not isinstance(index, Integral) or not isinstance(value, Integral) for index, value in rows.items()):
        raise ValueError("QROM rows must contain integer addresses and words")
    if any(not 0 <= index < 1 << len(address) or not 0 <= value < 1 << len(target) for index, value in rows.items()):
        raise ValueError("QROM row exceeds the address or target width")
    normalized = tuple(sorted((int(index), int(value)) for index, value in rows.items() if value))
    if not normalized:
        return
    flags = tuple(e.alloc(len(address)))
    counts = Counter()
    previous = None
    width = len(address)
    for index, value in normalized:
        counts["cx" if width else "x"] += value.bit_count()
        common = 0 if previous is None else width - (previous ^ index).bit_length()
        new = width - common
        zeros = new - (index & ((1 << new) - 1)).bit_count()
        counts["x"] += 4 * zeros
        counts["cx"] += 2 * int(common == 0 and width > 0)
        counts["ccx"] += 2 * (new - int(common == 0 and width > 0))
        previous = index
    e.qc.data.append(Block("qrom", (address, target, normalized, flags), +counts, "qrom"))
    e.free(flags)


@contextmanager
def _phase(name):
    token = _PHASE.set(name)
    try:
        yield
    finally:
        _PHASE.reset(token)


def _tagged(function, name):
    def call(*args, **kwargs):
        with _phase(name):
            return function(*args, **kwargs)
    return call


@contextmanager
def counting_backend():
    if _ACTIVE.get():
        raise RuntimeError("Count-only construction is confined to one worker and cannot be nested")
    token = _ACTIVE.set(True)
    modules = (primitives, circuits, shared, traversal, memory, qsvt, compact_qsvt, calibrated)
    replacements = {primitives.mcx: _count_mcx, primitives.add_const: _count_add,
                    primitives.sparse_qrom: _count_qrom,
                    shared._clip: _tagged(shared._clip, "prediction"),
                    shared._shifted_error_bound: _tagged(shared._shifted_error_bound, "prediction"),
                    shared.shared_frontier_rank: _tagged(shared.shared_frontier_rank, "correction_and_rank"),
                    qsvt.prepare_offsets: _tagged(qsvt.prepare_offsets, "range_preparation")}
    original_load = memory.load_qrom

    def load(e, *args, **kwargs):
        started = time.perf_counter()
        original_load(e, *args, **kwargs)
        event = e.memory_events[-1]
        event["qrom_operations"] = dict(e.qc.data.counts(event["start"], event["end"]))
        e.qrom_emission_seconds = getattr(e, "qrom_emission_seconds", 0.0) + time.perf_counter() - started

    replacements[original_load] = load
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(primitives, "_CappedCircuit", CountCircuit))
            for module in modules:
                stack.enter_context(patch.object(module, "list", _list, create=True))
                for name, value in tuple(vars(module).items()):
                    try:
                        replacement = replacements.get(value)
                    except TypeError:
                        continue
                    if replacement is not None:
                        stack.enter_context(patch.object(module, name, replacement))
            yield
    finally:
        _ACTIVE.reset(token)


def _native_counts(counts, rotations, toffoli):
    result = Counter()
    for name, number in counts.items():
        if name == "ccx":
            result.update({key: value * number for key, value in toffoli.items()})
        elif name in ("paired_rz", "paired_rz_dg", "rz"):
            continue
        else:
            result[name] += number
    for names in rotations:
        result.update(names)
    return +result


def count_resources(query, *, epsilon=1e-6, depth_work_limit=2_000_000):
    qc = query.circuit
    if not isinstance(qc, CountCircuit):
        raise ValueError("Expected a query built inside counting_backend")
    started = time.perf_counter()
    logical = qc.count_ops()
    rotations = sum(logical.get(name, 0) for name in ("rz", "paired_rz", "paired_rz_dg"))
    allowance = epsilon / (4 * max(1, rotations))
    template = _ccx_template()
    toffoli = dict(template.count_ops())
    ccx_gates = tuple((item.operation.name, tuple(template.find_bit(bit).index for bit in item.qubits))
                      for item in template.data)
    rotation_sequences, rotation_bounds, phase_units, by_block = [], [], 0, {}
    components = {}
    for block in qc.data.blocks:
        names = []
        if block.kind == "gate" and block.payload[0] in ("rz", "paired_rz", "paired_rz_dg"):
            name, bits, angle = next(block.gates())
            synthesized, observed, roundoff, units, phase_bound, certified = _rotation(angle, allowance)
            sequence = tuple(item.operation.name for item in synthesized.data)
            if name == "paired_rz_dg":
                sequence = tuple(_INVERSE.get(item, item) for item in reversed(sequence))
                units = -units
            names = sequence
            by_block[id(block)] = sequence
            rotation_sequences.append(sequence)
            rotation_bounds.append(certified)
            phase_units += units
        native = _native_counts(block.counts, [names] if names else [], toffoli)
        component = components.setdefault(block.phase, Counter())
        component.update(native)
    native = _native_counts(logical, rotation_sequences, toffoli)
    contract = math.fsum(rotation_bounds + ([64 * math.ulp(math.pi)] if phase_units % 16 else []))
    contract = math.nextafter(contract, math.inf) if contract else 0.0
    if contract > epsilon:
        raise ValueError("Symbolic native rotations exceed the same compiler error allowance")
    depth, t_depth = None, None
    if depth_work_limit is None or logical.total() <= depth_work_limit:
        levels, t_levels = [0] * qc.num_qubits, [0] * qc.num_qubits

        def apply(name, bits):
            level = max(levels[bit] for bit in bits) + 1
            t_level = max(t_levels[bit] for bit in bits) + int(name in ("t", "tdg"))
            for bit in bits:
                levels[bit], t_levels[bit] = level, t_level

        for block in qc.data.blocks:
            for name, bits, angle in block.gates():
                if name == "ccx":
                    for native_name, local_bits in ccx_gates:
                        apply(native_name, tuple(bits[index] for index in local_bits))
                elif name in ("rz", "paired_rz", "paired_rz_dg"):
                    for native_name in by_block[id(block)]:
                        apply(native_name, bits)
                else:
                    apply(name, bits)
        depth, t_depth = max(levels, default=0), max(t_levels, default=0)
    adjoint = Counter()
    for block in qc.data.blocks:
        if block.adjoint:
            sequence = by_block.get(id(block), ())
            adjoint.update(_native_counts(block.counts, [sequence] if sequence else [], toffoli))
    public = len({bit for bits in query.registers.values() for bit in bits})
    return dict(status="COUNTED", metric_source="EXACT_SYMBOLIC_EMISSION_OF_EXISTING_CIRCUIT",
                native_gates=native.total(), logical_gates=logical.total(), native_operations=dict(native),
                logical_operations=dict(logical), t_count=native["t"] + native["tdg"],
                circuit_depth=depth, t_depth=t_depth,
                depth_status="EXACT_STREAMED_NATIVE_SCHEDULE" if depth is not None else "NOT_COMPUTED_DEPTH_WORK_LIMIT",
                depth_work_limit=depth_work_limit, circuit_depth_lower_bound=math.ceil(native.total() / max(1, qc.num_qubits)),
                circuit_depth_upper_bound=native.total(), t_depth_lower_bound=math.ceil((native["t"] + native["tdg"]) / max(1, qc.num_qubits)),
                t_depth_upper_bound=native["t"] + native["tdg"],
                peak_qubits=qc.num_qubits, peak_live_qubits=query.emitter.peak_live,
                public_qubits=public, ancillary_qubits=qc.num_qubits - public,
                component_native_operations={key: dict(value) for key, value in components.items()},
                component_native_gates={key: value.total() for key, value in components.items()},
                adjoint_replay_native_gates=adjoint.total(),
                adjoint_scope="Overlapping diagnostic: gates replayed in adjoint orientation, including inverse arithmetic; not an additional additive component",
                synthesis_operator_error_bound=contract, rotation_count=rotations,
                native_basis=list(NATIVE_BASIS), compiler_policy="EXACT_7T_CCX_AND_PAIRED_GRIDSYNTH_RZ",
                optimization_level=0, accounting_seconds=time.perf_counter() - started,
                compressed_blocks=len(qc.data.blocks), hardware_throughput=None,
                throughput_status="NOT_MEASURED", quantum_simulation=False)
