from __future__ import annotations

import cmath
import math
import time

import numpy as np


class SimulationLimit(RuntimeError):
    pass


class SparseState(dict):
    def __init__(self, values=(), discarded_norm_bound=0.0):
        super().__init__(values)
        self.discarded_norm_bound = discarded_norm_bound


def pack(bits, value):
    if not 0 <= value < 1 << len(bits):
        raise ValueError("Register value does not fit")
    return sum(((value >> j) & 1) << bit for j, bit in enumerate(bits))


def unpack(state, bits):
    return sum(((state >> bit) & 1) << j for j, bit in enumerate(bits))


def permutation(circuit, basis):
    for item in circuit.data:
        bits = [circuit.find_bit(bit).index for bit in item.qubits]
        name = item.operation.name
        if name == "x":
            basis ^= 1 << bits[0]
        elif name in ("cx", "ccx"):
            if all(basis >> bit & 1 for bit in bits[:-1]):
                basis ^= 1 << bits[-1]
        else:
            raise ValueError(f"{name} is not a phase-free logical permutation gate")
    return basis


def _sparse_unitary(state, bits, matrix, max_states):
    mask = sum(1 << bit for bit in bits)
    result = {}
    for source, amplitude in state.items():
        local = unpack(source, bits)
        base = source & ~mask
        for target in range(1 << len(bits)):
            factor = matrix[target, local]
            if factor != 0:
                address = base | pack(bits, target)
                result[address] = result.get(address, 0j) + amplitude * factor
    discarded = math.sqrt(math.fsum(abs(value) ** 2 for value in result.values() if abs(value) <= 1e-15))
    result = SparseState({address: value for address, value in result.items() if abs(value) > 1e-15},
                         getattr(state, "discarded_norm_bound", 0.0) + discarded)
    if len(result) > max_states:
        raise SimulationLimit("Sparse state limit exceeded")
    return result


def sparse_evolve(circuit, initial, max_states=200000, timeout=120):
    started = time.perf_counter()
    state = SparseState(initial)
    from qiskit.quantum_info import Operator
    cache = {}
    for index, item in enumerate(circuit.data):
        if index % 512 == 0 and time.perf_counter() - started > timeout:
            raise SimulationLimit("Sparse simulation time limit exceeded")
        bits = [circuit.find_bit(bit).index for bit in item.qubits]
        name = item.operation.name
        if name in ("x", "cx", "ccx"):
            target = 1 << bits[-1]
            controls = sum(1 << bit for bit in bits[:-1])
            state = SparseState({address ^ target if address & controls == controls else address: value
                                 for address, value in state.items()}, state.discarded_norm_bound)
        elif len(bits) <= 2:
            key = name, tuple(float(x) for x in item.operation.params)
            if key not in cache:
                cache[key] = Operator(item.operation).data
            state = _sparse_unitary(state, bits, cache[key], max_states)
        else:
            raise ValueError(f"Unsupported sparse gate {name}")
    phase = cmath.exp(1j * float(circuit.global_phase))
    return SparseState({key: value * phase for key, value in state.items()}, state.discarded_norm_bound)


def state_error(actual, expected):
    return math.sqrt(math.fsum(abs(actual.get(k, 0j) - expected.get(k, 0j)) ** 2
                              for k in actual.keys() | expected.keys())) + getattr(actual, "discarded_norm_bound", 0.0) + getattr(expected, "discarded_norm_bound", 0.0)


def point_answer(records, query):
    import bisect
    position = bisect.bisect_left(records.keys, query)
    if position == records.n or records.keys[position] != query:
        return 0
    return 1 | (position << 1) | (records.payloads[position] << (1 + records.q))


def ideal_range(query, snapshot, lower, upper):
    import bisect
    registers, records = query.registers, snapshot.records
    source = pack(registers["lower"], lower) | pack(registers["upper"], upper)
    left = bisect.bisect_left(records.keys, lower)
    right = bisect.bisect_right(records.keys, upper) if lower <= upper else left
    if right <= left:
        return {source | pack(registers["empty"], 1): 1 + 0j}
    amplitude = 1 / math.sqrt(right - left)
    return {source | pack(registers["position"], i)
            | pack(registers["record"], records.keys[i] | (records.payloads[i] << records.key_width)): amplitude
            for i in range(left, right)}
