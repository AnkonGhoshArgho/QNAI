from .primitives import add_const, mcx
from .memory import load_qrom, inverse_events


def history_widths(snapshot, traversal="path"):
    if traversal == "path":
        return tuple(snapshot.path_widths)
    if traversal == "full_id":
        return (max(1, (len(snapshot.nodes) - 1).bit_length()),) * snapshot.height
    if traversal == "level_id":
        return tuple(max(1, (len(snapshot.frontier(depth)) - 1).bit_length()) for depth in range(1, snapshot.height + 1))
    raise ValueError("Unknown traversal representation")


def _encoded(digits, widths):
    return sum(digit << sum(widths[:index]) for index, digit in enumerate(digits))


def _inverse(e, start, stop):
    destination = e.mark()
    for instruction in reversed(list(e.qc.data[start:stop])):
        e.qc.append(instruction.operation.inverse(), instruction.qubits)
    inverse_events(e, start, stop, destination)


def forward_ids(e, snapshot, threshold, output, history, ordinary, traversal, kernel, **memory):
    widths = history_widths(snapshot, traversal)
    global_ids = {node.prefix: index for index, node in enumerate(snapshot.nodes)}
    stages = []
    offset = 0
    previous = []
    for depth in range(snapshot.height + 1):
        frontier = list(snapshot.frontier(depth))
        ids = {digits: global_ids[node.prefix] if traversal == "full_id" else index
               for index, (digits, node) in enumerate(frontier)}
        current = previous if depth else e.alloc(max(1, (len(snapshot.nodes) - 1).bit_length()) if traversal == "full_id" else 1)
        prefix = e.alloc(sum(snapshot.path_widths[:depth]))
        valid = e.alloc(1)[0]
        start = e.mark()
        if depth == 0:
            add_const(e, current, global_ids[snapshot.root.prefix] if traversal == "full_id" else 0)
        load_qrom(e, current, prefix + [valid],
                  {ids[digits]: _encoded(digits, snapshot.path_widths) | (1 << len(prefix)) for digits, _ in frontier}, "id_prefix")
        prefix_end = e.mark()
        if depth == snapshot.height:
            stages.append(kernel(e, snapshot, depth, threshold, prefix, output, controls=[ordinary, valid], **memory))
            _inverse(e, start, prefix_end)
        else:
            digit = e.alloc(snapshot.path_widths[depth])
            stages.append(kernel(e, snapshot, depth, threshold, prefix, digit, controls=[ordinary, valid], **memory))
            next_frontier = list(snapshot.frontier(depth + 1))
            next_ids = {digits: global_ids[node.prefix] if traversal == "full_id" else index
                        for index, (digits, node) in enumerate(next_frontier)}
            rows = {}
            for digits, node in frontier:
                choices = range(len(node.children)) if node.children else [0]
                for child in choices:
                    rows[ids[digits] | (child << len(current))] = next_ids[digits + (child,)]
            temporary = e.alloc(widths[depth])
            load_qrom(e, current + digit, temporary, rows, "id_transition")
            copied = e.mark()
            destination = history[offset:offset + widths[depth]]
            for source, target in zip(temporary, destination):
                mcx(e, [ordinary, valid, source], target)
            _inverse(e, start, copied)
            e.free(digit + temporary)
            previous = destination
            offset += widths[depth]
        e.free(prefix + [valid])
        if depth == 0:
            e.free(current)
    return stages
