from contextlib import contextmanager
from unittest.mock import patch

from qnli_v3 import shared
from qnli_v3.circuits import build_point, build_range
from qnli_v3.primitives import Emitter

from .counting import counting_backend


@contextmanager
def allocation_events(events, emitter=None):
    original_alloc, original_fresh, original_free = Emitter.alloc, Emitter.alloc_fresh, Emitter.free
    def alloc(current, width, name=None):
        bits = original_alloc(current, width, name)
        if emitter is None or current is emitter:
            events.append(dict(op="alloc", width=len(bits)))
        return bits
    def fresh(current, width, name=None):
        bits = original_fresh(current, width, name)
        if emitter is None or current is emitter:
            events.append(dict(op="fresh", width=len(bits)))
        return bits
    def free(current, bits):
        bits = list(bits)
        original_free(current, bits)
        if emitter is None or current is emitter:
            events.append(dict(op="free", width=len(bits)))
    with patch.object(Emitter, "alloc", alloc), patch.object(Emitter, "alloc_fresh", fresh), patch.object(Emitter, "free", free):
        yield


def interface_trace(snapshot, operation, memory, epsilon):
    if operation not in ("point", "range"):
        raise ValueError("Unknown allocation interface")
    events = []
    def hole(emitter, tree, depth, *args, **kwargs):
        events.append(dict(op="stage", depth=depth))
        return dict(allocation_hole=True, depth=depth)
    with counting_backend(), allocation_events(events), patch.object(shared, "shared_frontier_rank", hole):
        query = (build_point(snapshot, **memory) if operation == "point" else
                 build_range(snapshot, epsilon=epsilon, **memory))
    return dict(format="qnai.allocation_interface_trace.v1", events=events,
        height=snapshot.height, path_widths=list(snapshot.path_widths),
        observed_width_without_stages=query.circuit.num_qubits,
        scope="Nonexecuting interface allocation trace; clean stage holes must be replayed")


def replay_allocations(trace, stages):
    width = live = peak_live = allocations = fresh_allocations = holes = 0
    def apply(events):
        nonlocal width, live, peak_live, allocations, fresh_allocations, holes
        for event in events:
            if event["op"] == "stage":
                before = live
                holes += 1
                apply(stages[event["depth"]]["allocation_events"])
                if before != live:
                    raise AssertionError("A clean stage allocation macro leaks live scratch")
                continue
            count = event["width"]
            if not isinstance(count, int) or count < 0:
                raise ValueError("Invalid allocation trace width")
            if event["op"] == "alloc":
                width += max(0, count - (width - live))
                live += count
                allocations += count
            elif event["op"] == "fresh":
                width += count
                live += count
                fresh_allocations += count
            elif event["op"] == "free":
                live -= count
            else:
                raise ValueError("Unknown allocator event")
            if not 0 <= live <= width:
                raise AssertionError("Invalid composition of allocator events")
            peak_live = max(peak_live, live)
    apply(trace["events"])
    return dict(circuit_logical_width=width, peak_live_qubits=peak_live, final_live_qubits=live,
        reused_allocation_requests=allocations, fresh_allocation_requests=fresh_allocations,
        stage_invocations=holes, method="EXACT_ALLOCATOR_EVENT_REPLAY",
        scope="Circuit logical width and live allocations, not physical error-corrected qubits")
