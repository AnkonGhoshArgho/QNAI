from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from numbers import Integral

from .primitives import sparse_qrom


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class PreparedQROM(Mapping):
    __slots__ = ("_rows", "ordered", "nonzero", "address_width", "word_width", "one_bits", "_decoders", "_metadata", "_banks")

    def __setattr__(self, name, value):
        raise AttributeError("Prepared QROM tables are immutable")

    def __delattr__(self, name):
        raise AttributeError("Prepared QROM tables are immutable")

    def __init__(self, rows):
        if any(not isinstance(index, Integral) or not isinstance(value, Integral) for index, value in rows.items()):
            raise ValueError("QROM rows must contain integer addresses and words")
        copied = {int(index): int(value) for index, value in rows.items()}
        if any(index < 0 or value < 0 for index, value in copied.items()):
            raise ValueError("QROM rows must be nonnegative")
        object.__setattr__(self, '_rows', MappingProxyType(copied))
        object.__setattr__(self, 'ordered', tuple(sorted(copied.items())))
        object.__setattr__(self, 'nonzero', tuple((index, value) for index, value in self.ordered if value))
        object.__setattr__(self, 'address_width', max(copied, default=0).bit_length())
        object.__setattr__(self, 'word_width', max(copied.values(), default=0).bit_length())
        object.__setattr__(self, 'one_bits', sum(value.bit_count() for value in copied.values()))
        object.__setattr__(self, '_decoders', {})
        object.__setattr__(self, '_metadata', {})
        object.__setattr__(self, '_banks', {})

    def __getitem__(self, index):
        return self._rows[index]

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)

    def validate(self, address_width, word_width):
        if self.address_width > address_width or self.word_width > word_width:
            raise ValueError("QROM row exceeds the address or target width")

    def decoder(self, width):
        if width not in self._decoders:
            previous, edges, zeros, roots = None, 0, 0, 0
            for index, value in self.nonzero:
                common = 0 if previous is None else width - (previous ^ index).bit_length()
                new = width - common
                edges += new
                zeros += new - (index & ((1 << new) - 1)).bit_count()
                roots += int(common == 0 and width > 0)
                previous = index
            self._decoders[width] = MappingProxyType(dict(edges=edges, zeros=zeros, roots=roots))
        return self._decoders[width]

    def banks(self, partition, word_width):
        key = partition, word_width
        if key not in self._banks:
            rows = {}
            for index, value in self.ordered:
                high, slot = divmod(index, partition)
                rows[high] = rows.get(high, 0) | (value << (slot * word_width))
            self._banks[key] = PreparedQROM(rows)
        return self._banks[key]

    def metadata(self, address_width, word_width, partition, lookup):
        key = address_width, word_width, partition, lookup
        if key not in self._metadata:
            selected = self if partition == 1 else self.banks(partition, word_width)
            selector_width = address_width - (partition.bit_length() - 1)
            decoder = selected.decoder(selector_width)
            multiplier = 1 if partition == 1 else 2
            physical_rows = len(selected)
            physical_width = word_width * partition
            self._metadata[key] = dict(table_id=_digest([address_width, word_width, self.ordered]),
                address_bits=address_width, word_bits=word_width, rows=len(self),
                stored_bits=len(self) * word_width, one_bits=self.one_bits,
                decoder_edges=multiplier * decoder["edges"], lookup=lookup, swap_size=partition,
                physical_rows=physical_rows, physical_word_bits=physical_width,
                physical_stored_bits=physical_rows * physical_width,
                bank_padding_words=physical_rows * partition - len(self),
                selector_x=multiplier * 4 * decoder["zeros"],
                selector_cx=multiplier * 2 * decoder["roots"] + 4 * (partition - 1) * word_width,
                selector_ccx=multiplier * 2 * (decoder["edges"] - decoder["roots"]) + 2 * (partition - 1) * word_width)
        return dict(self._metadata[key])


def prepare_qrom(rows):
    return rows if isinstance(rows, PreparedQROM) else PreparedQROM(rows)


def load_qrom(e, address, target, rows, category="catalog"):
    address, target = list(address), list(target)
    rows = prepare_qrom(rows)
    rows.validate(len(address), len(target))
    lookup = getattr(e, "lookup", "direct")
    swap_size = getattr(e, "swap_size", 2)
    if lookup not in ("direct", "select_swap"):
        raise ValueError("Unknown coherent lookup implementation")
    if isinstance(swap_size, bool) or not isinstance(swap_size, int) or swap_size < 1 or swap_size & (swap_size - 1):
        raise ValueError("SelectSwap size must be a positive power of two")
    start = e.mark()
    partition = min(swap_size, 1 << len(address)) if lookup == "select_swap" else 1
    if partition == 1:
        sparse_qrom(e, address, target, rows)
    else:
        low = partition.bit_length() - 1
        banks = e.alloc(partition * len(target))
        bank_rows = rows.banks(partition, len(target))
        loaded = e.mark()
        sparse_qrom(e, address[low:], banks, bank_rows)
        load_end = e.mark()
        network_start = e.mark()
        for level in range(low):
            for base in range(0, partition, 1 << (level + 1)):
                for index in range(len(target)):
                    left = banks[base * len(target) + index]
                    right = banks[(base + (1 << level)) * len(target) + index]
                    e.qc.cx(right, left)
                    e.qc.ccx(address[level], left, right)
                    e.qc.cx(right, left)
        network_end = e.mark()
        for source, destination in zip(banks, target):
            e.qc.cx(source, destination)
        for instruction in reversed(list(e.qc.data[network_start:network_end])):
            e.qc.append(instruction.operation.inverse(), instruction.qubits)
        for instruction in reversed(list(e.qc.data[loaded:load_end])):
            e.qc.append(instruction.operation.inverse(), instruction.qubits)
        e.free(banks)
    if not hasattr(e, "memory_events"):
        e.memory_events = []
    operations = Counter(instruction.operation.name for instruction in e.qc.data[start:])
    e.memory_events.append(dict(rows.metadata(len(address), len(target), partition, lookup),
        start=start, end=e.mark(), category=category, inverse=False, qrom_operations=dict(operations)))


def inverse_events(e, start, stop, destination):
    if not hasattr(e, "memory_events"):
        return
    events = [dict(event) for event in e.memory_events
              if start <= event["start"] < event["end"] <= stop]
    for event in events:
        previous_start, previous_end = event["start"], event["end"]
        event["start"] = destination + stop - previous_end
        event["end"] = destination + stop - previous_start
        event["inverse"] = not event["inverse"]
        e.memory_events.append(event)


def aggregate_storage(layout_metadata_list):
    layouts = list(layout_metadata_list)
    if not layouts:
        raise ValueError("At least one materialized query layout is required")
    bases = [{name: layout["classical_storage"][name] for name in ("records_bytes", "model_bytes")}
             for layout in layouts]
    if any(base != bases[0] for base in bases[1:]):
        raise ValueError("Query layouts must describe the same frozen records and models")
    groups = {
        "descriptor_catalog_bytes": {"descriptors"}, "key_catalog_bytes": {"keys"},
        "tile_bytes": {"tiles"}, "traversal_catalog_bytes": {"id_prefix", "id_transition"},
        "record_catalog_bytes": {"records", "record_validity"}, "other_catalog_bytes": {"catalog"},
    }
    priority = {name: index for index, name in enumerate(groups)}
    tables = {}
    fields = ("address_bits", "word_bits", "rows", "stored_bits", "physical_rows",
              "physical_word_bits", "physical_stored_bits", "lookup", "swap_size")
    for layout in layouts:
        if layout.get("storage_status") != "ACTUAL_MATERIALIZED_CATALOGS" or "tables" not in layout:
            raise ValueError("Storage aggregation requires actual emitted query catalogs")
        for table in layout["tables"]:
            bucket = next((name for name, categories in groups.items() if table["category"] in categories),
                          "other_catalog_bytes")
            identifier = table["table_id"]
            if identifier in tables:
                previous, old_bucket = tables[identifier]
                if any(previous[field] != table[field] for field in fields):
                    raise ValueError("A shared catalog has inconsistent physical layout metadata")
                tables[identifier] = previous, min((bucket, old_bucket), key=priority.get)
            else:
                tables[identifier] = table, bucket
    storage = dict(bases[0])
    for name in groups:
        bits = sum(table["physical_stored_bits"] for table, bucket in tables.values() if bucket == name)
        storage[name] = (bits + 7) // 8
    storage["total_bytes"] = sum(storage.values())
    storage["materialized_catalog_count"] = len(tables)
    storage["policy"] = "frozen records and models once, plus union of materialized query catalogs deduplicated by table identity; category bit totals rounded to bytes"
    return storage


def packed_tiles(frontier, core, maximum_keys, word_width, compression):
    length = min(max((node.m for _, node in frontier), default=0), core + maximum_keys - 1)
    source = []
    for address, node in frontier:
        for row, start in enumerate(range(0, node.m, core)):
            source.append((address, row, list(node.table[start:start + length])))
    if compression == "prefix":
        residual = max((max((keys[0] ^ key).bit_length() for key in keys) for _, _, keys in source), default=0)
        width = word_width - residual + length * residual + length
    elif compression == "delta":
        residual = max(((keys[-1] - keys[0]).bit_length() for _, _, keys in source), default=0)
        width = word_width + max(0, length - 1) * residual + length
    elif compression == "raw":
        residual, width = word_width, length * (word_width + 1)
    else:
        raise ValueError("Unknown tile representation")
    rows = {}
    for address, row, keys in source:
        if compression == "prefix":
            value = keys[0] >> residual
            for index, key in enumerate(keys):
                value |= (key & ((1 << residual) - 1)) << (word_width - residual + index * residual)
                value |= 1 << (word_width - residual + length * residual + index)
        elif compression == "delta":
            value = keys[0]
            for index, key in enumerate(keys):
                if index:
                    value |= (key - keys[0]) << (word_width + (index - 1) * residual)
                value |= 1 << (word_width + max(0, length - 1) * residual + index)
        else:
            value = sum((key | (1 << word_width)) << (index * (word_width + 1)) for index, key in enumerate(keys))
        rows[address, row] = value
    slots = len(source) * length
    valid_slots = sum(len(keys) for _, _, keys in source)
    metadata = {"tile_core": core, "tile_slots": length, "tile_rows": len(source),
                "tile_word_bits": width, "compression": compression, "residual_bits": residual,
                "padding_slots": slots - valid_slots, "valid_slots": valid_slots,
                "duplicated_key_slots": valid_slots - sum(node.m for _, node in frontier),
                "duplication_upper_bound": math.ceil(length / core) if length else 0,
                "tile_catalog_bits": len(source) * width}
    return rows, width, residual, length, metadata


def tile_candidates(snapshot, max_qubits=None, max_candidates=32):
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    sizes = {1}
    for node in snapshot.nodes:
        if not node.m:
            continue
        maximum = min(node.m, node.m if node.model is None else node.model.e_high - node.model.e_low)
        sizes.update((node.m, max(1, maximum)))
        for rows in range(1, min(node.m, max_candidates) + 1):
            sizes.add(max(1, math.ceil(node.m / rows)))
        for index in range(1, node.m):
            if (node.table[index] ^ node.table[index - 1]).bit_length() != (node.table[index - 1] ^ node.table[0]).bit_length():
                sizes.add(index)
    if max_qubits is not None:
        if isinstance(max_qubits, bool) or not isinstance(max_qubits, int) or max_qubits < 1:
            raise ValueError("max_qubits must be positive or None")
        reserve = 3 * snapshot.records.key_width + 4 * snapshot.records.q + snapshot.records.payload_width + 2 * snapshot.path_bits + 4
        maximum_core = max(1, (max_qubits - reserve) // (snapshot.records.key_width + 1))
        sizes.update((maximum_core, max(1, maximum_core // 2)))
        sizes = {size for size in sizes if size <= maximum_core} | {1}
    ordered = sorted(sizes)
    if len(ordered) > max_candidates:
        positions = {index * (len(ordered) - 1) // (max_candidates - 1) for index in range(max_candidates)} if max_candidates > 1 else {0}
        ordered = [ordered[index] for index in sorted(positions)]
    return ordered


def analyze_layout(snapshot, memoryconfig=None, query=None, *, include_snapshot_size=True, **kwargs):
    settings = dict(memoryconfig or {})
    settings.update(kwargs)
    records = snapshot.records
    nodes = list(snapshot.nodes)
    model_bits = sum(max(1, abs(node.model.B).bit_length() + 1) + max(1, node.model.A.bit_length())
                     + max(1, abs(node.model.e_low).bit_length() + 1) + max(1, node.model.f.bit_length())
                     + max(1, abs(node.model.e_high).bit_length() + 1) + max(1, node.m.bit_length())
                     + 2 * (records.key_width + 1)
                     for node in nodes if node.model is not None)
    result = {"records": records.n, "key_bits": records.key_width, "payload_bits": records.payload_width,
              "record_data_bits": records.n * (records.key_width + records.payload_width),
              "model_parameter_bits": model_bits, "model_parameter_storage_policy": "A,f,m unsigned; B and certificate extrema signed; two owned endpoints",
              "node_count": len(nodes), "leaf_count": sum(node.is_leaf for node in nodes),
              "tree_height": snapshot.height, "leaf_sizes": sorted(node.size for node in nodes if node.is_leaf),
              "path_widths": list(snapshot.path_widths), "memory_configuration": settings,
              "snapshot_json_bytes": len(json.dumps(snapshot.to_dict(), sort_keys=True, indent=2, allow_nan=False).encode()) + 1 if include_snapshot_size else None,
              "tables": [], "stages": [], "layout_entries": []}
    descriptor_bits = key_bits = 0
    for depth in range(snapshot.height + 1):
        frontier = [(digits, node) for digits, node in snapshot.frontier(depth)
                    if depth == snapshot.height or not node.is_leaf]
        if not frontier:
            continue
        q = records.q if depth == snapshot.height else snapshot.path_widths[depth]
        fractional = max((node.model.f for _, node in frontier if node.model is not None), default=0)
        coefficients = [(0, 0, 0, node.m) if node.model is None else
                        (node.model.A << (fractional - node.model.f), node.model.B << (fractional - node.model.f),
                         node.model.e_low, node.model.e_high) for _, node in frontier]
        a_width = max(1, max(a for a, _, _, _ in coefficients).bit_length())
        numerator_width = max(2, max(a * ((1 << records.key_width) - 1) + abs(b)
                                     for a, b, _, _ in coefficients).bit_length() + 1)
        error_width = max(q + 2, max(max(abs(low), abs(high)) for _, _, low, high in coefficients).bit_length() + 2)
        if all(node.model is None for _, node in frontier):
            a_width = numerator_width = error_width = 0
        width = a_width + numerator_width + 2 * error_width + 2 * q + 1
        descriptor_bits += len(frontier) * width
        entry = {"kind": "descriptor", "depth": depth, "row_count": len(frontier), "width": width,
                 "data_bits": len(frontier) * width, "padding_slots": 0, "duplicate_valid_slots": 0,
                 "fractional_bits": fractional, "coefficient_bits": a_width,
                 "numerator_bits": numerator_width, "error_bits": error_width}
        result["layout_entries"].append(entry)
        if settings.get("access", "direct") == "direct":
            count = sum(node.m for _, node in frontier)
            key_bits += count * (records.key_width + 1)
            result["layout_entries"].append({"kind": "keys", "depth": depth, "row_count": count,
                                              "width": records.key_width + 1, "data_bits": count * (records.key_width + 1),
                                              "padding_slots": 0, "duplicate_valid_slots": 0, "r": records.key_width})
    if query is not None:
        events = getattr(query.emitter, "memory_events", [])
        tables = {}
        for event in events:
            tables.setdefault(event["table_id"], {key: value for key, value in event.items() if key not in ("start", "end", "inverse")})
        result["tables"] = list(tables.values())
        result["qrom_invocations"] = len(events)
        result["qrom_calls"] = len(events)
        result["qrom_emitted_gates"] = sum(event["end"] - event["start"] for event in events)
        result["selector_decoder_edges_per_invocation"] = sum(event["decoder_edges"] for event in events)
        result["selector_counts"] = {name: sum(event[name] for event in events)
                                      for name in ("selector_x", "selector_cx", "selector_ccx")}
        result["materialized_catalog_bits"] = sum(table["stored_bits"] for table in tables.values())
        result["materialized_catalog_bytes"] = (result["materialized_catalog_bits"] + 7) // 8
        rank = query.metadata.get("rank", query.metadata)
        result["stages"] = rank.get("stages", [])
    access = settings.get("access", "direct")
    result["tile_catalog_bits"] = 0
    result["tile_padding_slots"] = 0
    result["tile_duplicated_key_slots"] = 0
    if access == "tile":
        for depth in range(snapshot.height + 1):
            frontier = [(index, node) for index, (_, node) in enumerate(snapshot.frontier(depth))
                        if depth == snapshot.height or not node.is_leaf]
            maximum = max((min(node.m, node.m if node.model is None else node.model.e_high - node.model.e_low)
                           for _, node in frontier), default=0)
            if maximum:
                _, _, _, _, meta = packed_tiles(frontier, settings.get("tile_core", 1), maximum,
                                                records.key_width, settings.get("compression", "raw"))
                result.setdefault("tile_stages", []).append(dict(depth=depth, **meta))
                result["layout_entries"].append({"kind": "tiles", "depth": depth, "row_count": meta["tile_rows"],
                                                  "width": meta["tile_word_bits"], "data_bits": meta["tile_catalog_bits"],
                                                  "padding_slots": meta["padding_slots"],
                                                  "duplicate_valid_slots": meta["duplicated_key_slots"], "r": meta["residual_bits"]})
                result["tile_catalog_bits"] += meta["tile_catalog_bits"]
                result["tile_padding_slots"] += meta["padding_slots"]
                result["tile_duplicated_key_slots"] += meta["duplicated_key_slots"]
    for field in ("record_data_bits", "model_parameter_bits", "tile_catalog_bits"):
        result[field.replace("_bits", "_bytes")] = (result[field] + 7) // 8
    result["classical_storage"] = {
        "records_bytes": result["record_data_bytes"], "model_bytes": result["model_parameter_bytes"],
        "descriptor_catalog_bytes": (descriptor_bits + 7) // 8,
        "key_catalog_bytes": (key_bits + 7) // 8, "tile_bytes": result["tile_catalog_bytes"],
        "policy": "bit-packed frozen records, models, and materialized read-only catalogs; excludes Python objects and circuit bytes",
    }
    id_bits = 0
    if settings.get("traversal", "path") != "path":
        from .traversal import history_widths
        widths = history_widths(snapshot, settings["traversal"])
        for depth in range(snapshot.height + 1):
            frontier = snapshot.frontier(depth)
            word_width = sum(snapshot.path_widths[:depth]) + 1
            count = len(frontier)
            result["layout_entries"].append({"kind": "id_prefix", "depth": depth,
                                              "row_count": count, "width": word_width,
                                              "data_bits": count * word_width, "padding_slots": 0,
                                              "duplicate_valid_slots": 0})
            id_bits += count * word_width
            if depth < snapshot.height:
                count = sum(len(node.children) if node.children else 1 for _, node in frontier)
                word_width = widths[depth]
                id_bits += count * word_width
                result["layout_entries"].append({"kind": "id_transition", "depth": depth,
                                                  "row_count": count, "width": word_width,
                                                  "data_bits": count * word_width, "padding_slots": 0,
                                                  "duplicate_valid_slots": 0})
        result["history_widths"] = list(widths)
    else:
        result["history_widths"] = list(snapshot.path_widths)
    result["classical_storage"]["traversal_catalog_bytes"] = (id_bits + 7) // 8
    if query is not None:
        categories = {name: sum(table["physical_stored_bits"] for table in result["tables"] if table["category"] in kinds)
                      for name, kinds in {
                          "descriptor_catalog_bytes": {"descriptors"}, "key_catalog_bytes": {"keys"},
                          "tile_bytes": {"tiles"}, "traversal_catalog_bytes": {"id_prefix", "id_transition"},
                          "record_catalog_bytes": {"records", "record_validity"}, "other_catalog_bytes": {"catalog"},
                      }.items()}
        result["classical_storage"].update({name: (bits + 7) // 8 for name, bits in categories.items()})
        result["bank_padding_words"] = sum(table["bank_padding_words"] for table in result["tables"])
        result["storage_status"] = "ACTUAL_MATERIALIZED_CATALOGS"
    else:
        result["storage_status"] = "EXACT_LOGICAL_CATALOGS_BEFORE_LOOKUP_BANK_PACKING"
    result["classical_storage"]["total_bytes"] = sum(value for key, value in result["classical_storage"].items() if key.endswith("_bytes"))
    return result
