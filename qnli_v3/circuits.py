from __future__ import annotations

import math
from dataclasses import dataclass, field

from .model import Snapshot
from .primitives import (
    Emitter, add_const, add_register, affine_accumulate, equal_const,
    less_const, less_register, mcx,
)
from .memory import load_qrom as sparse_qrom, inverse_events
from .traversal import history_widths


@dataclass
class QueryCircuit:
    emitter: Emitter
    registers: dict[str, list[int]]
    metadata: dict = field(default_factory=dict)

    @property
    def circuit(self):
        return self.emitter.qc

    @property
    def private(self):
        public = {b for v in self.registers.values() for b in v}
        return [i for i in range(self.circuit.num_qubits) if i not in public]


def _copy(e, source, target, controls=()):
    for a, b in zip(source, target):
        mcx(e, [*controls, a], b)


def _inverse(e, begin, end):
    destination = e.mark()
    for item in reversed(list(e.qc.data[begin:end])):
        e.qc.append(item.operation.inverse(), item.qubits)
    inverse_events(e, begin, end, destination)


def _clip_shift(e, numerator, fractional, maximum, target):
    mark = e.mark()
    below, positive = e.alloc(2)
    less_const(e, numerator, maximum << fractional, below)
    e.qc.x(numerator[-1])
    e.qc.cx(numerator[-1], positive)
    e.qc.x(numerator[-1])
    start = e.mark()
    for a, b in zip(numerator[fractional:], target):
        mcx(e, [positive, below, a], b)
    e.qc.x(below)
    for j, b in enumerate(target):
        if maximum >> j & 1:
            mcx(e, [positive, below], b)
    e.qc.x(below)
    _inverse(e, mark, start)
    e.free([below, positive])


def _predict(e, threshold, node, rank_width):
    m, p = node.m, e.alloc(rank_width)
    model = node.model
    magnitude = model.A * ((1 << len(threshold)) - 1) + abs(model.B)
    width = max(2, magnitude.bit_length() + 1)
    numerator = e.alloc(width)
    begin = e.mark()
    affine_accumulate(e, threshold, numerator, model.A, model.B)
    copied = e.mark()
    _clip_shift(e, numerator, model.f, m, p)
    _inverse(e, begin, copied)
    e.free(numerator)
    return p


def _bounds(e, p, error, maximum):
    width = max(len(p) + 2, abs(error).bit_length() + 2)
    scratch, out = e.alloc(width), e.alloc(len(p))
    mark = e.mark()
    _copy(e, p, scratch)
    add_const(e, scratch, error)
    copied = e.mark()
    _clip_shift(e, scratch, 0, maximum, out)
    _inverse(e, mark, copied)
    e.free(scratch)
    return out


def _direct_correction(e, threshold, node, low, high, answer, max_h):
    q, w = len(answer), len(threshold)
    index, key = e.alloc(q + 1), e.alloc(w + 1)
    comparison, in_window, zero = e.alloc(3)
    for level in reversed(range(max_h.bit_length())):
        mark = e.mark()
        _copy(e, low, index)
        add_register(e, answer[level + 1:], index[level + 1:])
        add_const(e, index, (1 << level) - 1)
        sparse_qrom(e, index, key, {
            i: int(value) | (1 << w) for i, value in enumerate(node.table)
        })
        less_register(e, index, high + [zero], in_window)
        less_register(e, key[:w], threshold, comparison)
        before_copy = e.mark()
        mcx(e, [key[-1], in_window, comparison], answer[level])
        _inverse(e, mark, before_copy)
    e.free(index + key + [comparison, in_window, zero])


def _tile_rows(table, core, length, w, compression):
    source = [table[start:start + length] for start in range(0, len(table), core)]
    if compression == "prefix":
        r = max((max((row[0] ^ x).bit_length() for x in row) for row in source), default=0)
        width = w - r + length * r + length
        rows = {}
        for i, row in enumerate(source):
            value = row[0] >> r
            for j, key in enumerate(row):
                value |= (key & ((1 << r) - 1)) << (w - r + j * r)
                value |= 1 << (w - r + length * r + j)
            rows[i] = value
        return rows, width, r
    if compression == "delta":
        r = max(((row[-1] - row[0]).bit_length() for row in source), default=0)
        width = w + max(0, length - 1) * r + length
        rows = {}
        for i, row in enumerate(source):
            value = row[0]
            for j, key in enumerate(row):
                if j:
                    value |= (key - row[0]) << (w + (j - 1) * r)
                value |= 1 << (w + max(0, length - 1) * r + j)
            rows[i] = value
        return rows, width, r
    width = length * (w + 1)
    return {i: sum((key | (1 << w)) << (j * (w + 1))
                   for j, key in enumerate(row)) for i, row in enumerate(source)}, width, w


def _tile_correction(e, threshold, node, low, high, answer, max_h, core, compression):
    q, w, m = len(answer), len(threshold), node.m
    length = min(m, core + max_h - 1)
    rows, width, r = _tile_rows(list(node.table), core, length, w, compression)
    tile = e.alloc(max(1, (len(rows) - 1).bit_length()))
    flag = e.alloc(1)[0]
    begin = e.mark()
    for boundary in range(core, m + 1, core):
        less_const(e, low, boundary, flag)
        e.qc.x(flag)
        add_const(e, tile, 1, controls=[flag])
        e.qc.x(flag)
        less_const(e, low, boundary, flag)
    cache = e.alloc(width)
    sparse_qrom(e, tile, cache, rows)
    base = e.alloc(q + 1)
    affine_accumulate(e, tile, base, core, 0)
    setup_end = e.mark()
    key = e.alloc(w)
    below, above, key_less, zero = e.alloc(4)
    for slot in range(length):
        start = e.mark()
        add_const(e, base, slot)
        less_register(e, base, low + [zero], below)
        e.qc.x(below)
        less_register(e, base, high + [zero], above)
        if compression == "prefix":
            _copy(e, cache[:w - r], key[r:])
            _copy(e, cache[w - r + slot * r:w - r + (slot + 1) * r], key[:r])
            valid = cache[w - r + length * r + slot]
        elif compression == "delta":
            _copy(e, cache[:w], key)
            if slot:
                add_register(e, cache[w + (slot - 1) * r:w + slot * r], key)
            valid = cache[w + max(0, length - 1) * r + slot]
        else:
            _copy(e, cache[slot * (w + 1):slot * (w + 1) + w], key)
            valid = cache[slot * (w + 1) + w]
        less_register(e, key, threshold, key_less)
        copied = e.mark()
        add_const(e, answer, 1, controls=[below, above, key_less, valid])
        _inverse(e, start, copied)
    _inverse(e, begin, setup_end)
    e.free([flag, below, above, key_less, zero] + key + base + cache + tile)


def _local_rank(e, threshold, node, access, tile_core, compression):
    q = max(1, node.m.bit_length())
    if node.model is None:
        p, low, high = [e.alloc(q) for _ in range(3)]
        add_const(e, high, node.m)
        max_h = node.m
    else:
        p = _predict(e, threshold, node, q)
        low = _bounds(e, p, node.model.e_low, node.m)
        high = _bounds(e, p, node.model.e_high, node.m)
        max_h = min(node.m, node.model.e_high - node.model.e_low)
    answer = e.alloc(q)
    if max_h:
        if access == "tile":
            _tile_correction(e, threshold, node, low, high, answer, max_h, tile_core, compression)
        else:
            _direct_correction(e, threshold, node, low, high, answer, max_h)
    add_register(e, low, answer)
    return answer, p + low + high


def _prefix_value(prefix, widths):
    value, shift = 0, 0
    for digit, width in zip(prefix, widths):
        value |= digit << shift
        shift += width
    return value


def forward_rank(e, snapshot, threshold, output, path, access="direct", tile_core=1, compression="raw", backend="shared",
                 correction="binary", traversal="path", lookup="direct", swap_size=2):
    w, q = snapshot.records.key_width, snapshot.records.q
    if len(threshold) != w + 1 or len(output) != q or len(path) != sum(history_widths(snapshot, traversal)):
        raise ValueError("Rank interface widths do not match the snapshot")
    if access not in ("direct", "tile") or compression not in ("raw", "prefix", "delta") or tile_core < 1:
        raise ValueError("Unsupported correction memory configuration")
    if backend not in ("shared", "specialized"):
        raise ValueError("Unsupported arithmetic backend")
    if correction not in ("binary", "count"):
        raise ValueError("Unsupported correction kernel")
    if access == "direct" and compression != "raw":
        raise ValueError("Direct memory uses raw keys; compression requires tiled access")
    if backend == "specialized" and (access != "direct" or correction != "binary"):
        raise ValueError("The specialized diagnostic supports direct binary correction only")
    if traversal != "path" and backend != "shared":
        raise ValueError("ID traversal references require the shared stage kernel")
    e.lookup, e.swap_size = lookup, swap_size
    start = e.mark()
    ordinary = e.alloc(1)[0]
    e.qc.x(ordinary)
    e.qc.cx(threshold[-1], ordinary)
    offset = 0
    stage_metadata = []
    if traversal != "path":
        from .traversal import forward_ids
        from .shared import shared_frontier_rank
        stage_metadata = forward_ids(e, snapshot, threshold[:w], output, path, ordinary, traversal,
                                     shared_frontier_rank, access=access, tile_core=tile_core,
                                     compression=compression, correction=correction)
    for depth in range(snapshot.height + 1) if traversal == "path" else []:
        if backend == "shared":
            from .shared import shared_frontier_rank
            destination = output if depth == snapshot.height else path[offset:offset + snapshot.path_widths[depth]]
            stage_metadata.append(shared_frontier_rank(e, snapshot, depth, threshold[:w],
                                                       path[:offset], destination, controls=[ordinary],
                                                       access=access, tile_core=tile_core,
                                                       compression=compression, correction=correction))
            if depth < snapshot.height:
                offset += snapshot.path_widths[depth]
            continue
        frontier = [node for node in snapshot.nodes if len(node.prefix) == depth]
        frontier += [node for node in snapshot.nodes if node.is_leaf and len(node.prefix) < depth]
        if not frontier:
            continue
        mode_width = max(1, (len(frontier) - 1).bit_length())
        mode = e.alloc(mode_width + 1)
        catalog_rows = {}
        for i, node in enumerate(frontier):
            prefix = (*node.prefix, *([0] * (depth - len(node.prefix))))
            catalog_rows[_prefix_value(prefix, snapshot.path_widths)] = i | (1 << mode_width)
        sparse_qrom(e, path[:offset], mode, catalog_rows)
        for i, node in enumerate(frontier):
            if depth < snapshot.height and node.is_leaf:
                continue
            if depth == snapshot.height and not node.is_leaf:
                raise ValueError("A terminal frontier contains an internal node")
            selected = e.alloc(1)[0]
            select_mark = e.mark()
            equal_const(e, mode, i | (1 << mode_width), selected, controls=[ordinary])
            local_begin = e.mark()
            rank, helpers = _local_rank(e, threshold[:w], node, access, tile_core, compression)
            if depth == snapshot.height:
                global_rank = e.alloc(q)
                _copy(e, rank, global_rank)
                add_const(e, global_rank, node.start)
                copy_mark = e.mark()
                _copy(e, global_rank, output, controls=[selected])
            else:
                global_rank = []
                copy_mark = e.mark()
                width = snapshot.path_widths[depth]
                _copy(e, rank, path[offset:offset + width], controls=[selected])
            _inverse(e, local_begin, copy_mark)
            e.free(rank + helpers + global_rank)
            _inverse(e, select_mark, local_begin)
            e.free([selected])
        sparse_qrom(e, path[:offset], mode, catalog_rows)
        e.free(mode)
        if depth < snapshot.height:
            offset += snapshot.path_widths[depth]
    e.qc.cx(threshold[-1], ordinary)
    e.qc.x(ordinary)
    e.free([ordinary])
    sentinel = e.alloc(1)[0]
    equal_const(e, threshold, 1 << w, sentinel)
    for j, bit in enumerate(output):
        if snapshot.records.n >> j & 1:
            e.qc.cx(sentinel, bit)
    equal_const(e, threshold, 1 << w, sentinel)
    e.free([sentinel])
    return {"forward_gates": len(e.qc.data) - start,
            "path_bits": len(path), "selection": "sparse_prefix_catalog_and_explicit_mode_controls",
            "memory": access, "tile_core": tile_core, "compression": compression,
            "arithmetic_backend": backend, "stages": stage_metadata,
            "correction": correction, "traversal": traversal, "lookup": lookup,
            "swap_size": swap_size, "history_widths": list(history_widths(snapshot, traversal))}


def _record_rows(snapshot):
    records = snapshot.records
    return {i: int(k) | (int(v) << records.key_width) | (1 << (records.key_width + records.payload_width))
            for i, (k, v) in enumerate(zip(records.keys, records.payloads))}


def build_rank(snapshot: Snapshot, **memory):
    e = Emitter("rank")
    threshold = e.alloc(snapshot.records.key_width + 1, "threshold")
    rank = e.alloc(snapshot.records.q, "rank")
    path = e.alloc(sum(history_widths(snapshot, memory.get("traversal", "path"))), "path")
    metadata = forward_rank(e, snapshot, threshold, rank, path, **memory)
    return QueryCircuit(e, {"threshold": threshold, "rank": rank, "path": path}, metadata)


def build_point(snapshot: Snapshot, **memory):
    records = snapshot.records
    e = Emitter("point")
    query = e.alloc(records.key_width, "query")
    answer = e.alloc(1 + records.q + records.payload_width, "answer")
    threshold_high = e.alloc(1)
    rank = e.alloc(records.q)
    path = e.alloc(sum(history_widths(snapshot, memory.get("traversal", "path"))))
    begin = e.mark()
    rank_metadata = forward_rank(e, snapshot, query + threshold_high, rank, path, **memory)
    record = e.alloc(records.key_width + records.payload_width + 1)
    sparse_qrom(e, rank, record, _record_rows(snapshot), "records")
    equal = e.alloc(1)[0]
    for a, b in zip(query, record):
        e.qc.cx(a, b)
    equal_const(e, record[:records.key_width], 0, equal, controls=[record[-1]])
    for a, b in zip(query, record):
        e.qc.cx(a, b)
    copying = e.mark()
    e.qc.cx(equal, answer[0])
    _copy(e, rank, answer[1:1 + records.q], controls=[equal])
    _copy(e, record[records.key_width:-1], answer[1 + records.q:], controls=[equal])
    _inverse(e, begin, copying)
    e.free(threshold_high + rank + path + record + [equal])
    return QueryCircuit(e, {"query": query, "answer": answer}, {
        "query_type": "exact_point_xor", "rank": rank_metadata,
        "snapshot_hash": snapshot.snapshot_hash,
        "answer_format": "found | first_position<<1 | payload<<(1+rank_width)",
    })


def build_range(snapshot: Snapshot, epsilon=None, preparation="compact", qsvt_plan=None, **memory):
    from .qsvt import prepare_offsets

    records = snapshot.records
    epsilon = snapshot.config.epsilon if epsilon is None else epsilon
    e = Emitter("range")
    lower_query = e.alloc(records.key_width, "lower")
    upper_query = e.alloc(records.key_width, "upper")
    empty = e.alloc(1, "empty")
    position = e.alloc(records.q, "position")
    result_record = e.alloc(records.key_width + records.payload_width, "record")
    lower_high = e.alloc(1)
    successor = e.alloc(records.key_width + 1)
    low_rank, upper_rank, count = [e.alloc(records.q) for _ in range(3)]
    lower_path, upper_path = [e.alloc(sum(history_widths(snapshot, memory.get("traversal", "path")))) for _ in range(2)]
    ranks_begin = e.mark()
    _copy(e, upper_query, successor)
    add_const(e, successor, 1)
    lower_metadata = forward_rank(e, snapshot, lower_query + lower_high, low_rank, lower_path, **memory)
    upper_metadata = forward_rank(e, snapshot, successor, upper_rank, upper_path, **memory)
    ranks_end = e.mark()
    count_begin = e.mark()
    nonreversed = e.alloc(1)[0]
    less_register(e, upper_query, lower_query, nonreversed)
    e.qc.x(nonreversed)
    _copy(e, upper_rank, count, controls=[nonreversed])
    subtract = e.mark()
    add_register(e, low_rank, count, controls=[nonreversed])
    adding = list(e.qc.data[subtract:])
    del e.qc.data[subtract:]
    for item in reversed(adding):
        e.qc.append(item.operation.inverse(), item.qubits)
    e.qc.x(nonreversed)
    less_register(e, upper_query, lower_query, nonreversed)
    count_end = e.mark()
    equal_const(e, count, 0, empty[0])
    if preparation == "calibrated":
        from .calibrated import prepare_offsets_calibrated
        preparation, retained = prepare_offsets_calibrated(e, count, position, empty[0], epsilon, records.n)
    else:
        preparation, retained = prepare_offsets(e, count, position, empty[0], epsilon,
                                                backend=preparation, phase_plan=qsvt_plan)
    e.qc.x(empty[0])
    add_register(e, low_rank, position, controls=[empty[0]])
    valid = e.alloc(1)
    guarded_rows = {i | (1 << records.q): word for i, word in _record_rows(snapshot).items()}
    sparse_qrom(e, position + empty, result_record + valid, guarded_rows, "records")
    sparse_qrom(e, position + empty, valid, {i | (1 << records.q): 1 for i in range(records.n)}, "record_validity")
    _inverse(e, count_begin, count_end)
    _inverse(e, ranks_begin, ranks_end)
    e.qc.x(empty[0])
    e.free(lower_high + successor + low_rank + upper_rank + count + lower_path + upper_path + [nonreversed] + valid)
    return QueryCircuit(e, {
        "lower": lower_query, "upper": upper_query, "empty": empty,
        "position": position, "record": result_record,
    }, {"query_type": "inclusive_range_state", "snapshot_hash": snapshot.snapshot_hash,
        "preparation": preparation, "retained_preparation_controls": retained,
        "rank": lower_metadata, "upper_rank": upper_metadata,
        "epsilon": epsilon, "range_output_requires_zero_initialization": True})
