from .primitives import add_const, add_register, less_register, less_const, equal_const, affine_accumulate, mcx
from .memory import load_qrom, packed_tiles, inverse_events


def _copy(e, source, target, controls=()):
    for left, right in zip(source, target):
        mcx(e, [*controls, left], right)


def _inverse(e, start, stop):
    destination = e.mark()
    for instruction in reversed(list(e.qc.data[start:stop])):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)
    inverse_events(e, start, stop, destination)


def _subtract(e, source, target):
    start = e.mark()
    add_register(e, source, target)
    instructions = list(e.qc.data[start:])
    del e.qc.data[start:]
    for instruction in reversed(instructions):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)


def _resident_correction(e, frontier, prefix, threshold, low, high, answer, maximum, core, compression, correction):
    q, w = len(answer), len(threshold)
    rows, width, residual, length, metadata = packed_tiles(frontier, core, maximum, w, compression)
    allocated = []

    def alloc(size):
        bits = e.alloc(size)
        allocated.extend(bits)
        return bits

    tile = alloc(q)
    cache = alloc(width)
    base = alloc(q + 1)
    flag = alloc(1)[0]
    zero = alloc(1)[0]
    local_less = alloc(1)[0]
    delta_zero = alloc(residual) if compression == "delta" else []
    begin = e.mark()
    for boundary in range(core, max(node.m for _, node in frontier) + 1, core):
        less_const(e, low, boundary, flag)
        e.qc.x(flag)
        add_const(e, tile, 1, controls=[flag])
        e.qc.x(flag)
        less_const(e, low, boundary, flag)
    encoded_rows = {address | (row << len(prefix)): word for (address, row), word in rows.items()}
    load_qrom(e, prefix + tile, cache, encoded_rows, "tiles")
    affine_accumulate(e, tile, base, core, 0)
    if compression == "prefix":
        high_less, high_equal = alloc(2)
        prefix_bits = cache[:w - residual]
        less_register(e, prefix_bits, threshold[residual:], high_less)
        for left, right in zip(threshold[residual:], prefix_bits):
            e.qc.cx(left, right)
        equal_const(e, prefix_bits, 0, high_equal)
        for left, right in zip(threshold[residual:], prefix_bits):
            e.qc.cx(left, right)
    elif compression == "delta":
        difference = alloc(w + 1)
        positive, below_range, above_range = alloc(3)
        _copy(e, threshold, difference)
        _subtract(e, cache[:w], difference)
        e.qc.x(positive)
        e.qc.cx(difference[-1], positive)
        less_const(e, difference, 1 << residual, below_range)
        e.qc.x(below_range)
        mcx(e, [positive, below_range], above_range)
        e.qc.x(below_range)
    setup_end = e.mark()

    def slot(index):
        if compression == "raw":
            return cache[index * (w + 1):index * (w + 1) + w], cache[index * (w + 1) + w]
        if compression == "prefix":
            start = w - residual + index * residual
            return cache[start:start + residual], cache[w - residual + length * residual + index]
        bits = delta_zero if index == 0 else cache[w + (index - 1) * residual:w + index * residual]
        return bits, cache[w + max(0, length - 1) * residual + index]

    def compare(bits, output):
        if compression == "raw":
            less_register(e, bits, threshold, output)
        elif compression == "prefix":
            e.qc.cx(high_less, output)
            less_register(e, bits, threshold[:residual], local_less)
            mcx(e, [high_equal, local_less], output)
            less_register(e, bits, threshold[:residual], local_less)
        else:
            e.qc.cx(above_range, output)
            less_register(e, bits, difference[:residual], local_less)
            mcx(e, [positive, below_range, local_less], output)
            less_register(e, bits, difference[:residual], local_less)

    key_less, in_window = alloc(2)
    if correction == "count":
        lower_mask = alloc(1)[0]
        for index in range(length):
            start = e.mark()
            add_const(e, base, index)
            less_register(e, base, low + [zero], lower_mask)
            e.qc.x(lower_mask)
            less_register(e, base, high + [zero], in_window)
            bits, valid = slot(index)
            compare(bits, key_less)
            copied = e.mark()
            add_const(e, answer, 1, controls=[lower_mask, in_window, valid, key_less])
            _inverse(e, start, copied)
    else:
        index, offset = alloc(q + 1), alloc(q + 1)
        selected = alloc((w if compression == "raw" else residual) + 1)
        for level in reversed(range(maximum.bit_length())):
            start = e.mark()
            _copy(e, low, index)
            add_register(e, answer[level + 1:], index[level + 1:])
            add_const(e, index, (1 << level) - 1)
            _copy(e, index, offset)
            _subtract(e, base, offset)
            for position in range(length):
                equal_const(e, offset, position, flag)
                bits, valid = slot(position)
                _copy(e, bits, selected[:-1], [flag])
                mcx(e, [flag, valid], selected[-1])
                equal_const(e, offset, position, flag)
            compare(selected[:-1], key_less)
            less_register(e, index, high + [zero], in_window)
            copied = e.mark()
            mcx(e, [selected[-1], in_window, key_less], answer[level])
            _inverse(e, start, copied)
    _inverse(e, begin, setup_end)
    e.free(allocated)
    metadata["resident_correction"] = correction
    metadata["comparison_arithmetic"] = {"raw": "full_width", "prefix": "prefix_then_residual", "delta": "signed_query_minus_base_then_residual"}[compression]
    return metadata


def _prefix_value(prefix, widths):
    value = 0
    shift = 0
    for digit, width in zip(prefix, widths):
        value |= digit << shift
        shift += width
    return value


def _clip(e, source, fractional, maximum, target):
    width = max(1, len(source) - fractional, len(maximum))
    left, right = e.alloc(width), e.alloc(width)
    positive, below = e.alloc(2)
    start = e.mark()
    _copy(e, source[fractional:], left)
    _copy(e, maximum, right)
    less_register(e, left, right, below)
    e.qc.x(positive)
    e.qc.cx(source[-1], positive)
    copied = e.mark()
    _copy(e, left, target, [positive, below])
    e.qc.x(below)
    _copy(e, maximum, target, [positive, below])
    e.qc.x(below)
    _inverse(e, start, copied)
    e.free(left + right + [positive, below])


def _shifted_error_bound(e, prediction, error, maximum):
    scratch, output = e.alloc(len(error)), e.alloc(len(prediction))
    start = e.mark()
    _copy(e, prediction, scratch)
    add_register(e, error, scratch)
    copied = e.mark()
    _clip(e, scratch, 0, maximum, output)
    _inverse(e, start, copied)
    e.free(scratch)
    return output


def shared_frontier_rank(e, snapshot, depth, threshold, prefix, result, controls=(),
                         access="direct", tile_core=1, compression="raw", correction="binary"):
    if access not in ("direct", "tile") or compression not in ("raw", "prefix", "delta") or correction not in ("binary", "count"):
        raise ValueError("Unsupported coherent correction configuration")
    if isinstance(tile_core, bool) or not isinstance(tile_core, int) or tile_core < 1:
        raise ValueError("Tile core must be a positive integer")
    if access == "direct" and compression != "raw":
        raise ValueError("Direct memory uses raw keys; compression requires tiled access")
    threshold, prefix, result, controls = map(list, (threshold, prefix, result, controls))
    if not 0 <= depth <= snapshot.height:
        raise ValueError("Depth lies outside the hierarchy")
    if len(threshold) != snapshot.records.key_width or len(prefix) != sum(snapshot.path_widths[:depth]):
        raise ValueError("Threshold or path-prefix width does not match this frontier")
    expected = snapshot.records.q if depth == snapshot.height else snapshot.path_widths[depth]
    if len(result) != expected:
        raise ValueError("Result width does not match this frontier")
    if len(set(threshold + prefix + result + controls)) != len(threshold + prefix + result + controls):
        raise ValueError("Frontier inputs, result, and copy controls must be disjoint")
    frontier = [(digits, node) for digits, node in snapshot.frontier(depth)
                if depth == snapshot.height or not node.is_leaf]
    if not frontier:
        return {"backend": "shared_descriptor", "forward_gates": 0, "descriptor_width": 0}
    w, q = len(threshold), len(result)
    separator_only = all(node.model is None for _, node in frontier)
    fractional = max((node.model.f for _, node in frontier if node.model is not None), default=0)
    parameters = []
    for digits, node in frontier:
        if node.model is None:
            a, b, low_error, high_error = 0, 0, 0, node.m
        else:
            shift = fractional - node.model.f
            a, b = node.model.A << shift, node.model.B << shift
            low_error, high_error = node.model.e_low, node.model.e_high
        parameters.append((digits, node, a, b, low_error, high_error))
    coefficient_width = max(1, max(value[2] for value in parameters).bit_length())
    numerator_bound = max(a * ((1 << w) - 1) + abs(b)
                          for _, _, a, b, _, _ in parameters)
    numerator_width = max(2, numerator_bound.bit_length() + 1)
    error_bound = max(max(abs(low), abs(high)) for _, _, _, _, low, high in parameters)
    error_width = max(q + 2, error_bound.bit_length() + 2)
    if separator_only:
        coefficient_width = numerator_width = error_width = 0
    widths = [coefficient_width, numerator_width, error_width, error_width, q, q, 1]
    descriptor_width = sum(widths)
    descriptor = e.alloc(descriptor_width)
    fields, position = [], 0
    for width in widths:
        fields.append(descriptor[position:position + width])
        position += width
    a_bits, b_bits, low_error_bits, high_error_bits, maximum, span_start, valid = fields
    rows = {}
    keys = {}
    for digits, node, a, b, low_error, high_error in parameters:
        address = _prefix_value(digits, snapshot.path_widths)
        values = [a, b, low_error, high_error, node.m,
                  node.start if depth == snapshot.height else 0, 1]
        word, shift = 0, 0
        for value, width in zip(values, widths):
            word |= (value % (1 << width)) << shift
            shift += width
        rows[address] = word
        for index, key in enumerate(node.table):
            keys[address | (index << len(prefix))] = int(key) | (1 << w)
    start = e.mark()
    load_qrom(e, prefix, descriptor, rows, "descriptors")
    if separator_only:
        numerator, prediction = [], []
        low, high = e.alloc(q), e.alloc(q)
        _copy(e, maximum, high)
    else:
        numerator, prediction = e.alloc(numerator_width), e.alloc(q)
        numerator_start = e.mark()
        _copy(e, b_bits, numerator)
        for ai, coefficient in enumerate(a_bits):
            for ti, threshold_bit in enumerate(threshold):
                add_const(e, numerator, 1 << (ai + ti), controls=[coefficient, threshold_bit])
        numerator_end = e.mark()
        _clip(e, numerator, fractional, maximum, prediction)
        _inverse(e, numerator_start, numerator_end)
        low = _shifted_error_bound(e, prediction, low_error_bits, maximum)
        high = _shifted_error_bound(e, prediction, high_error_bits, maximum)
    answer = e.alloc(q)
    max_h = max(min(node.m, high_error - low_error)
                for _, node, _, _, low_error, high_error in parameters)
    tile_metadata = {}
    if max_h and access == "tile":
        tile_metadata = _resident_correction(e, [(address, node) for (digits, node), address in
                                                 zip(frontier, [_prefix_value(digits, snapshot.path_widths) for digits, _ in frontier])],
                                             prefix, threshold, low, high, answer, max_h,
                                             tile_core, compression, correction)
    elif max_h and correction == "count":
        key = e.alloc(w + 1)
        lower_mask, upper_mask, comparison = e.alloc(3)
        for index in range(max(node.m for _, node in frontier)):
            probe_start = e.mark()
            words = {_prefix_value(digits, snapshot.path_widths): int(node.table[index]) | (1 << w)
                     for digits, node in frontier if index < node.m}
            load_qrom(e, prefix, key, words, "keys")
            less_const(e, low, index + 1, lower_mask)
            less_const(e, high, index + 1, upper_mask)
            e.qc.x(upper_mask)
            less_register(e, key[:w], threshold, comparison)
            copied = e.mark()
            add_const(e, answer, 1, controls=[key[-1], lower_mask, upper_mask, comparison])
            _inverse(e, probe_start, copied)
        e.free(key + [lower_mask, upper_mask, comparison])
    elif max_h:
        index, key = e.alloc(q + 1), e.alloc(w + 1)
        comparison, in_window, zero = e.alloc(3)
        for level in reversed(range(max_h.bit_length())):
            probe_start = e.mark()
            _copy(e, low, index)
            add_register(e, answer[level + 1:], index[level + 1:])
            add_const(e, index, (1 << level) - 1)
            load_qrom(e, prefix + index, key, keys, "keys")
            less_register(e, index, high + [zero], in_window)
            less_register(e, key[:w], threshold, comparison)
            copied = e.mark()
            mcx(e, [key[-1], in_window, comparison], answer[level])
            _inverse(e, probe_start, copied)
        e.free(index + key + [comparison, in_window, zero])
    add_register(e, low, answer)
    if depth == snapshot.height:
        add_register(e, span_start, answer)
    copied = e.mark()
    _copy(e, answer, result, controls + valid)
    _inverse(e, start, copied)
    e.free(descriptor + numerator + prediction + low + high + answer)
    return {
        "backend": "shared_descriptor",
        "forward_gates": len(e.qc.data) - start,
        "descriptor_width": descriptor_width,
        "common_fractional_precision": fractional,
        "coefficient_width": coefficient_width,
        "signed_numerator_width": numerator_width,
        "signed_error_width": error_width,
        "frontier_rows": len(rows),
        "frontier_key_rows": len(keys),
        "maximum_correction_keys": max_h,
        "coherent_model_arithmetic_evaluations": 0 if separator_only else 1,
        "separator_zero_predictor_specialized": separator_only,
        "all_helpers_cleaned": True,
        "resident_correction": correction,
        **tile_metadata,
    }
