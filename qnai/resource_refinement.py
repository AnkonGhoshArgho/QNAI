import hashlib
import json
from dataclasses import replace

from qnli_v3.model import TreeSpec
from qnli_v3.memory import prepare_qrom
from qnli_v3.shared import _prefix_value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _natural(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def blocker_indices(bounds, target_rounds):
    target_rounds = _natural(target_rounds, "target_rounds")
    values = tuple(_natural(value, "correction bound") for value in bounds)
    return tuple(i for i, value in enumerate(values) if value >= 1 << target_rounds)


def correction_bound(node):
    return node.m if node.model is None else min(node.m, node.model.e_high - node.model.e_low)


def node_identity(node):
    return digest(dict(span=[node.start, node.end], owned=node.owned, table=node.table,
                       children=[child.span for child in node.children],
                       model=None if node.model is None else node.model.to_dict()))


def stage_plan(snapshot, depth, target_rounds=None):
    _natural(depth, "depth")
    if depth > snapshot.height:
        raise ValueError("Stage exceeds snapshot height")
    terminal = depth == snapshot.height
    frontier = [(digits, node) for digits, node in snapshot.frontier(depth)
                if terminal or not node.is_leaf]
    result_width = snapshot.records.q if terminal else snapshot.path_widths[depth]
    fractional = max((node.model.f for _, node in frontier if node.model), default=0)
    separator_only = all(node.model is None for _, node in frontier)
    rows = []
    for digits, node in frontier:
        model = node.model
        a, b = (0, 0) if model is None else (
            model.A << (fractional - model.f), model.B << (fractional - model.f))
        errors = (0, node.m) if model is None else (model.e_low, model.e_high)
        transformations = dict(refit="SUPPORTED", collapse="SUPPORTED",
            split="SUPPORTED" if node.size > 1 else "UNSPLITTABLE_RECORD_SPAN",
            repartition="SUPPORTED" if node.size > 1 else "UNSPLITTABLE_RECORD_SPAN",
            remove_predictor="SUPPORTED" if model else "NO_PREDICTOR")
        rows.append(dict(node_id=node_identity(node), node_prefix=list(node.prefix),
            catalog_digits=list(digits), span=[node.start, node.end], owned=list(node.owned),
            reachable=node.owned[0] <= node.owned[1], kind="leaf" if node.is_leaf else "internal",
            learned=model is not None, table_length=node.m, correction_bound=correction_bound(node),
            coefficient=a, intercept=b, fractional_bits=0 if model is None else model.f,
            errors=list(errors), numerator_bound=a * ((1 << snapshot.records.key_width) - 1) + abs(b),
            error_magnitude=max(map(abs, errors)), transformations=transformations))
    maximum = max((row["correction_bound"] for row in rows), default=0)
    rounds = maximum.bit_length()
    coefficient_width = max(1, max((row["coefficient"] for row in rows), default=0).bit_length())
    numerator_width = max(2, max((row["numerator_bound"] for row in rows), default=0).bit_length() + 1)
    error_width = max(result_width + 2,
                      max((row["error_magnitude"] for row in rows), default=0).bit_length() + 2)
    if separator_only:
        coefficient_width = numerator_width = error_width = 0
    widths = dict(coefficient=coefficient_width, numerator=numerator_width, error=error_width,
                  descriptor=coefficient_width + numerator_width + 2 * error_width + 2 * result_width + 1)
    if not frontier:
        widths["descriptor"] = 0
    target = max(0, rounds - 1) if target_rounds is None else _natural(target_rounds, "target_rounds")
    blockers = [rows[i]["node_id"] for i in blocker_indices(
        [row["correction_bound"] for row in rows], target)]
    field_widths = [coefficient_width, numerator_width, error_width, error_width,
                    result_width, result_width, 1]
    descriptors, keys = {}, {}
    for row, (digits, node) in zip(rows, frontier):
        address = _prefix_value(digits, snapshot.path_widths)
        row["encoded_catalog_address"] = address
        values = [row["coefficient"], row["intercept"], *row["errors"], node.m,
                  node.start if terminal else 0, 1]
        word, shift = 0, 0
        for value, width in zip(values, field_widths):
            word |= (value % (1 << width)) << shift
            shift += width
        if address in descriptors:
            raise ValueError("Compiled frontier has duplicate encoded addresses")
        descriptors[address] = word
        keys.update({address | (index << sum(snapshot.path_widths[:depth])):
                     int(key) | (1 << snapshot.records.key_width)
                     for index, key in enumerate(node.table)})
    def catalog(values, address_width, word_width):
        table = prepare_qrom(values)
        table.validate(address_width, word_width)
        return table.metadata(address_width, word_width, 1, "direct")
    catalogs = dict(descriptors=catalog(descriptors, sum(snapshot.path_widths[:depth]),
                                       widths["descriptor"]),
                    keys=catalog(keys, sum(snapshot.path_widths[:depth]) + result_width + 1,
                                 snapshot.records.key_width + 1))
    compiled = dict(format="qnai.compiled_stage_identity.v2", terminal=terminal,
        prefix_widths=list(snapshot.path_widths[:depth]), result_width=result_width,
        key_width=snapshot.records.key_width, copy_control_width=1,
        common_fractional_precision=fractional, separator_only=separator_only, widths=widths,
        maximum_correction_keys=maximum,
        catalogs={name: dict(table_id=value["table_id"], address_bits=value["address_bits"],
                            word_bits=value["word_bits"]) for name, value in catalogs.items()},
        kernel=dict(access="direct", compression="raw", correction="binary", traversal="path",
                    lookup="direct", backend="shared"))
    plan = dict(format="qnai.compiled_stage_plan.v2", depth=depth, terminal=terminal,
        prefix_width=sum(snapshot.path_widths[:depth]), result_width=result_width,
        prefix_widths=list(snapshot.path_widths[:depth]), catalogs=catalogs,
        compiled_identity=compiled,
        key_width=snapshot.records.key_width, common_fractional_precision=fractional,
        separator_only=separator_only, widths=widths, frontier=rows,
        maximum_correction_keys=maximum, binary_probe_rounds=rounds,
        target_rounds=target, blocker_threshold=1 << target, blockers=blockers,
        required_actions=[dict(node_id=row["node_id"], **dict(row["transformations"],
                          split=("ZERO_ROUND_TARGET_REQUIRES_CERTIFIED_RANK" if target == 0
                                 and row["span"][1] - row["span"][0] > 1
                                 else row["transformations"]["split"])))
                          for row in rows if row["node_id"] in blockers],
        scope="Shared descriptor, direct QROM, raw keys, binary correction, path traversal")
    plan["stage_id"] = digest(compiled)
    return plan


def width_blockers(plan, dimension, target_width):
    target_width = _natural(target_width, "target_width")
    settings = {"coefficient": ("coefficient", 1, target_width),
                "numerator": ("numerator_bound", 2, target_width - 1),
                "error": ("error_magnitude", plan["result_width"] + 2, target_width - 2)}
    if dimension not in settings:
        raise ValueError("Width dimension must be coefficient, numerator, or error")
    field, minimum, exponent = settings[dimension]
    if plan["separator_only"]:
        return dict(dimension=dimension, target_width=target_width, blockers=[],
                    attainable=True, assumption="Arithmetic is omitted for an all-separator stage")
    attainable = target_width >= minimum
    blockers = [row["node_id"] for row in plan["frontier"]
                if not attainable or row[field] >= 1 << exponent]
    return dict(dimension=dimension, target_width=target_width, blockers=blockers,
                attainable=attainable,
                assumption="Fixed frontier, result width, common precision and rescaled coefficients; recompute after edits")


def stage_plans(snapshot):
    return [stage_plan(snapshot, depth) for depth in range(snapshot.height + 1)]


def _rewrite(root, replacements, prefix=()):
    if prefix in replacements:
        return replacements[prefix]
    if not root.children:
        return root
    return replace(root, children=tuple(_rewrite(child, replacements, prefix + (i,))
                                        for i, child in enumerate(root.children)))


def coordinated_proposals(snapshot, root, policy, ledgers=()):
    by_prefix = {}
    pending = [((), root)]
    while pending:
        prefix, spec = pending.pop()
        by_prefix[prefix] = spec
        pending.extend((prefix + (i,), child) for i, child in enumerate(spec.children))
    actual_nodes = {node_identity(node): node for node in snapshot.nodes}
    costs = {row["stage_id"]: row for row in ledgers}
    plans = stage_plans(snapshot)
    targets = []
    for plan in plans:
        ledger = costs.get(plan["stage_id"], {})
        probes = ledger.get("probes", [])
        for target in range(plan["binary_probe_rounds"]):
            saved = sum(row["complete_stage_native_gates"] for row in probes if row["level"] >= target)
            targets.append((-saved, plan["depth"], -target, plan, target))
    for _, _, _, plan, target in sorted(targets, key=lambda row: row[:3]):
        chosen = [plan["frontier"][i] for i in blocker_indices(
            [row["correction_bound"] for row in plan["frontier"]], target)]
        ids = [row["node_id"] for row in chosen]
        base = dict(parent_stage=plan["stage_id"], old_rounds=plan["binary_probe_rounds"],
                    target_rounds=target, blocker_threshold=1 << target, blockers=ids,
                    old_depth=plan["depth"], target_is_guaranteed=False,
                    mapping_rule="Rebuild ownership, promoted frontiers and widths after every edit")
        for action in ("repartition", "refit", "collapse"):
            edits, handled, unhandled = {}, [], []
            for row in chosen:
                node = actual_nodes[row["node_id"]]
                prefix = tuple(row["node_prefix"])
                spec = by_prefix[prefix]
                if (spec.start, spec.end) != node.span:
                    raise ValueError("Stale semantic node mapping")
                if action == "repartition":
                    count = min(node.size, policy.fallback_fanout, 1 << target)
                    if count < 2:
                        unhandled.append(dict(node_id=row["node_id"], reason="TARGET_ALLOWS_NO_VALID_SPLIT"))
                        continue
                    edges = [node.start + node.size * i // count for i in range(count + 1)]
                    replacement = TreeSpec(node.start, node.end, learned=False,
                        children=tuple(TreeSpec(a, b, learned=False) for a, b in zip(edges, edges[1:])))
                elif action == "refit":
                    replacement = replace(spec, learned=True, precision=policy.precision_choices[0])
                else:
                    replacement = TreeSpec(node.start, node.end, learned=True,
                                           precision=policy.precision_choices[0])
                edits[prefix] = replacement
                handled.append(row["node_id"])
            if edits:
                details = dict(base, action=action, handled=handled, unhandled=unhandled)
                yield _rewrite(root, edits), "refine_provable_" + action, details
    for plan in sorted(plans, key=lambda p: (-costs.get(p["stage_id"], {}).get("native_gates", 0), p["depth"])):
        for dimension in ("numerator", "coefficient", "error"):
            width = plan["widths"][dimension]
            if width == 0:
                continue
            group = width_blockers(plan, dimension, width - 1)
            chosen = [row for row in plan["frontier"] if row["node_id"] in group["blockers"] and row["learned"]]
            if not chosen:
                continue
            edits = {tuple(row["node_prefix"]): replace(by_prefix[tuple(row["node_prefix"])],
                     learned=False, precision=None) for row in chosen}
            yield _rewrite(root, edits), "refine_provable_width", dict(parent_stage=plan["stage_id"],
                old_depth=plan["depth"], dimension=dimension, old_width=width, target_width=width - 1,
                blockers=group["blockers"], handled=[row["node_id"] for row in chosen],
                unhandled=[dict(node_id=node_id, reason="NO_PREDICTOR_TO_REMOVE") for node_id in group["blockers"]
                           if node_id not in {row["node_id"] for row in chosen}],
                target_is_guaranteed=False, action="remove_predictor",
                assumption=group["assumption"])
