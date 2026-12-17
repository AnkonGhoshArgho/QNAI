from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace

from .model import BuilderConfig, LayoutSpec, Records, TreeSpec, _canonical, _integer, build_snapshot, fit_predictor, layout_from_snapshot, layout_has_models


@dataclass(frozen=True)
class AdaptivePolicy:
    fanout_choices: tuple = (2, 3, 4)
    precision_choices: tuple = (0, 8, 16)
    leaf_capacity: int = 16
    fallback_fanout: int = 4
    fallback_leaf_capacity: int = 16
    max_window: int | None = None
    max_depth: int | None = None
    max_layouts: int = 64
    max_proposals: int = 256
    max_evaluations: int = 64
    refinement_steps: int = 2
    max_model_fits: int = 100000
    precision_policy: str = "auto"

    def __post_init__(self):
        if self.precision_policy not in ("auto", "fixed"):
            raise ValueError("precision_policy must be auto or fixed")
        for name, minimum in (("fanout_choices", 2), ("precision_choices", 0)):
            values = tuple(dict.fromkeys(_integer(value, name, minimum) for value in getattr(self, name)))
            if not values:
                raise ValueError(f"{name} cannot be empty")
            object.__setattr__(self, name, values)
        for name, minimum in (("leaf_capacity", 1), ("fallback_fanout", 2), ("fallback_leaf_capacity", 1), ("max_layouts", 1), ("max_proposals", 1), ("max_evaluations", 1), ("refinement_steps", 0), ("max_model_fits", 1)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        for name, minimum in (("max_window", 1), ("max_depth", 0)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(value, name, minimum))

    def to_dict(self):
        return {name: list(value) if isinstance(value, tuple) else value for name, value in vars(self).items()}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - set(cls().to_dict()):
            raise ValueError("Invalid adaptive policy fields")
        return cls(**value)


@dataclass(frozen=True)
class CandidateSet:
    layouts: tuple
    report: dict
    selected: LayoutSpec | None = None

    def __iter__(self):
        return iter(self.layouts)

    def __len__(self):
        return len(self.layouts)


class _BudgetExhausted(RuntimeError):
    pass


def _nodes(root, prefix=()):
    yield prefix, root
    for digit, child in enumerate(root.children):
        yield from _nodes(child, prefix + (digit,))


def _replace(root, prefix, replacement):
    if not prefix:
        return replacement
    children = list(root.children)
    children[prefix[0]] = _replace(children[prefix[0]], prefix[1:], replacement)
    return replace(root, children=tuple(children))


def _structure_id(root):
    return hashlib.sha256(_canonical(root.to_dict())).hexdigest()


def _config(policy):
    return BuilderConfig(fanouts=(policy.fallback_fanout,), leaf_capacity=policy.fallback_leaf_capacity, precisions=policy.precision_choices, max_window=policy.max_window, max_depth=policy.max_depth, adaptive_policy=policy.to_dict(), precision_policy=policy.precision_policy)


class _Recorder:
    def __init__(self, records, policy, operation, on_certified=None, certified_layouts=None):
        self.records, self.policy = records, policy
        self.layouts, self.proposals, self.seen = [], [], {}
        self.model_fits = 0
        self.started = time.perf_counter()
        self.stop_reason = None
        self.operation = operation
        self.on_certified = on_certified
        self.certified_layouts = dict(certified_layouts or {})

    def reserve_fits(self, count):
        if self.model_fits + count > self.policy.max_model_fits:
            self.stop_reason = "MODEL_FIT_WORK_LIMIT"
            raise _BudgetExhausted(self.stop_reason)
        self.model_fits += count

    def best_model(self, table, owned):
        candidates = []
        for precision in self.policy.precision_choices:
            self.reserve_fits(1)
            candidates.append(fit_predictor(table, owned, precision, precision_policy=self.policy.precision_policy))
        return min(candidates, key=lambda item: (min(item.m + 1, item.e_high - item.e_low + 1), item.numerator_width(self.records.key_width), item.f))

    def record(self, root, name, details=None):
        if len(self.proposals) >= self.policy.max_proposals:
            self.stop_reason = "PROPOSAL_WORK_LIMIT"
            raise _BudgetExhausted(self.stop_reason)
        layout = LayoutSpec(root, name=name, policy={"generator": "qnli_v3.adaptive.v1", "policy": self.policy.to_dict(), "proposal": {} if details is None else details})
        identity = _structure_id(root)
        proposal = {"proposal_id": len(self.proposals), "layout_id": layout.fingerprint, "structure_id": identity, "source": name, "layout": layout.to_dict(), "status": "PROPOSED"}
        self.proposals.append(proposal)
        if identity in self.seen:
            proposal.update(status="DUPLICATE", duplicate_of=self.seen[identity])
            return None
        self.seen[identity] = proposal["proposal_id"]
        if len(self.layouts) >= self.policy.max_layouts:
            proposal["status"] = "OMITTED_LAYOUT_LIMIT"
            self.stop_reason = "LAYOUT_WORK_LIMIT"
            return None
        needed = sum((1 if spec.precision is not None else len(self.policy.precision_choices)) for _, spec in _nodes(root) if spec.learned is not False)
        try:
            self.reserve_fits(needed)
            known = self.certified_layouts.get(identity)
            snapshot = None if known is not None else build_snapshot(self.records, config=_config(self.policy), layout=layout)
        except _BudgetExhausted as error:
            proposal.update(status="REJECTED_WORK_LIMIT", reason=str(error))
            return None
        except (ValueError, OverflowError, RecursionError) as error:
            proposal.update(status="REJECTED_CERTIFICATE", reason=str(error))
            return None
        summary = known if known is not None else dict(height=snapshot.height, path_bits=snapshot.path_bits, node_count=len(snapshot.nodes), learned_nodes=sum(node.model is not None for node in snapshot.nodes), maximum_window=max((node.max_window for node in snapshot.nodes if node.model is not None), default=0))
        self.certified_layouts[identity] = summary
        proposal.update(status="CERTIFIED_LAYOUT", **summary)
        self.layouts.append(layout)
        if self.on_certified is not None:
            self.on_certified(layout, snapshot)
        return layout

    def finish(self, selected=None, extra=None):
        if self.stop_reason is None and len(self.layouts) >= self.policy.max_layouts:
            self.stop_reason = "LAYOUT_WORK_LIMIT"
        report = {"format": "qnli_v3.adaptive_candidates.v1", "operation": self.operation, "records_fingerprint": self.records.fingerprint, "policy": self.policy.to_dict(), "proposals": self.proposals, "proposal_count": len(self.proposals), "certified_layout_count": len(self.layouts), "model_fit_evaluations": self.model_fits, "stop_reason": self.stop_reason, "construction_seconds": time.perf_counter() - self.started, "scope": "finite recorded heuristic search; no global optimality claim", "selected_layout": None if selected is None else selected.fingerprint}
        if extra is not None:
            report.update(extra)
        return CandidateSet(tuple(self.layouts), report, selected)


def _balanced(start, end, fanout, capacity, learned=False, precision=None):
    size = end - start
    if size <= capacity:
        return TreeSpec(start, end, learned=learned, precision=precision)
    count = min(size, fanout)
    edges = [start + size * digit // count for digit in range(count + 1)]
    return TreeSpec(start, end, tuple(_balanced(a, b, fanout, capacity, learned, precision) for a, b in zip(edges, edges[1:])), learned, precision)


def _owned_children(records, edges, owned):
    separators = tuple(records.keys[position - 1] for position in edges[1:-1])
    return tuple((max(owned[0], separators[digit - 1] + 1) if digit else owned[0], min(owned[1], separators[digit]) if digit < len(edges) - 2 else owned[1]) for digit in range(len(edges) - 1))


def _edges(records, start, end, fanout, strategy, model=None):
    size = end - start
    fanout = min(size, fanout)
    edges = [start]
    radius = max(1, size // (2 * fanout))
    for digit in range(1, fanout):
        anchor = start + size * digit // fanout
        lower = max(edges[-1] + 1, anchor - radius)
        upper = min(end - (fanout - digit), anchor + radius)
        if strategy == "balanced":
            chosen = min(upper, max(lower, anchor))
        else:
            def score(position):
                gap = records.keys[position] - records.keys[position - 1]
                residual = 0 if model is None else abs((position - start) - model.predict(records.keys[position]))
                return (residual if strategy == "residual" else gap, gap, -abs(position - anchor), -position)
            chosen = max(range(lower, upper + 1), key=score)
        edges.append(chosen)
    return tuple(edges + [end])


def _adaptive_tree(recorder, start, end, owned, depth, strategy):
    policy, records = recorder.policy, recorder.records
    size = end - start
    if not size or owned[0] > owned[1]:
        return TreeSpec(start, end, learned=False)
    table = records.keys[start:end]
    best = recorder.best_model(table, owned)
    window = min(size + 1, best.e_high - best.e_low + 1)
    target = policy.max_window if policy.max_window is not None else policy.leaf_capacity + 1
    if window <= target:
        return TreeSpec(start, end, learned=True, precision=best.f)
    if size == 1 or policy.max_depth is not None and depth >= policy.max_depth:
        return TreeSpec(start, end, learned=False)
    desired = max(2, (window - 1 + target - 1) // target)
    count = min((min(size, value) for value in policy.fanout_choices), key=lambda value: (abs(value - desired), value))
    edges = _edges(records, start, end, count, strategy, best)
    intervals = _owned_children(records, edges, owned)
    children = tuple(_adaptive_tree(recorder, a, b, interval, depth + 1, strategy) for a, b, interval in zip(edges, edges[1:], intervals))
    separators = tuple(records.keys[position - 1] for position in edges[1:-1])
    model = recorder.best_model(separators, owned)
    acceptable = policy.max_window is None or min(len(separators) + 1, model.e_high - model.e_low + 1) <= policy.max_window
    return TreeSpec(start, end, children, acceptable, model.f if acceptable else None)


def _neighbors(records, layout, policy):
    entries = list(_nodes(layout.root))
    modes = [(False, None)] + [(True, precision) for precision in policy.precision_choices]

    def models():
        for prefix, node in entries:
            for learned, precision in modes:
                if node.learned == learned and node.precision == precision:
                    continue
                yield _replace(layout.root, prefix, replace(node, learned=learned, precision=precision)), "local_model_choice", {"prefix": list(prefix), "learned": learned, "precision": precision}

    def merges():
        for prefix, node in reversed(entries):
            if not node.children:
                continue
            for learned, precision in modes:
                replacement = TreeSpec(node.start, node.end, learned=learned, precision=precision, max_window=node.max_window)
                yield _replace(layout.root, prefix, replacement), "bottom_up_subtree_merge", {"prefix": list(prefix), "learned": learned, "precision": precision}

    def growth():
        for prefix, node in reversed(entries):
            for digit in range(len(node.children) - 1):
                left, right = node.children[digit:digit + 2]
                for learned, precision in modes:
                    grown = TreeSpec(left.start, right.end, learned=learned, precision=precision)
                    children = node.children[:digit] + (grown,) + node.children[digit + 2:]
                    replacement = grown if len(children) == 1 else replace(node, children=children)
                    yield _replace(layout.root, prefix, replacement), "contiguous_region_growth", {"prefix": list(prefix), "first_child": digit, "learned": learned, "precision": precision}

    def partitions():
        for prefix, node in entries:
            if node.end - node.start <= 1:
                continue
            for fanout in policy.fanout_choices:
                if fanout > node.end - node.start:
                    continue
                for strategy in ("balanced", "gaps"):
                    edges = _edges(records, node.start, node.end, fanout, strategy)
                    children = tuple(TreeSpec(a, b, learned=False) for a, b in zip(edges, edges[1:]))
                    replacement = replace(node, children=children)
                    yield _replace(layout.root, prefix, replacement), "fanout_or_split_refit", {"prefix": list(prefix), "fanout": fanout, "partition": strategy}

    iterators = [iter(generator()) for generator in (models, merges, growth, partitions)]
    while iterators:
        remaining = []
        for iterator in iterators:
            try:
                yield next(iterator)
                remaining.append(iterator)
            except StopIteration:
                pass
        iterators = remaining


def generate_layouts(records, policy=None, *, on_certified=None):
    if not isinstance(records, Records):
        raise ValueError("Adaptive construction requires Records")
    policy = AdaptivePolicy() if policy is None else policy
    if not isinstance(policy, AdaptivePolicy):
        raise ValueError("policy must be AdaptivePolicy")
    recorder = _Recorder(records, policy, "GENERATE", on_certified)
    try:
        recorder.record(_balanced(0, records.n, policy.fallback_fanout, policy.fallback_leaf_capacity), "balanced_separator_fallback")
        if len(recorder.layouts) >= policy.max_layouts:
            return recorder.finish()
        seeds = []
        for strategy in ("gaps", "residual", "balanced"):
            root = _adaptive_tree(recorder, 0, records.n, (0, (1 << records.key_width) - 1), 0, strategy)
            layout = recorder.record(root, "data_dependent_split_refit", {"partition": strategy})
            if layout is not None:
                seeds.append(layout)
            if len(recorder.layouts) >= policy.max_layouts:
                return recorder.finish()
        for precision in policy.precision_choices:
            recorder.record(_balanced(0, records.n, policy.fallback_fanout, policy.leaf_capacity, True, precision), "balanced_learned_seed", {"precision": precision})
        for seed in seeds[:1]:
            for root, name, details in _neighbors(records, seed, policy):
                recorder.record(root, name, details)
                if len(recorder.layouts) >= policy.max_layouts:
                    break
    except _BudgetExhausted as error:
        recorder.stop_reason = str(error)
    return recorder.finish()


def _cost_key(result, layout):
    if result is None:
        return None
    if isinstance(result, dict):
        if not str(result.get("status", "")).startswith(("CERTIFIED_FEASIBLE", "FEASIBLE", "SELECTED")):
            return None
        depth = result.get("objective_depth", result.get("depth", max((operation.get("circuit_depth", 0) for operation in result.get("operations", {}).values()), default=0)))
        storage = result.get("classical_storage_bytes", 0)
        values = (result["objective_native_gates"], result["peak_qubits"], depth, storage)
    elif isinstance(result, (tuple, list)) and result:
        values = tuple(result)
    else:
        raise ValueError("The resource callback must return a feasible cost tuple, candidate result, or None")
    identifier = result.get("canonical_layout_identifier", _structure_id(layout.root)) if isinstance(result, dict) else _structure_id(layout.root)
    if not isinstance(identifier, str):
        raise ValueError("A canonical callback layout identifier must be a string")
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or isinstance(value, float) and not math.isfinite(value) or value < 0:
            raise ValueError("Resource callback costs must be finite nonnegative numbers")
    return (*values, identifier)


def refine_layouts(records, initial_layouts, evaluate, policy=None, *, on_certified=None, certified_layouts=None):
    if not isinstance(records, Records) or not callable(evaluate):
        raise ValueError("Refinement requires Records and a complete-circuit resource callback")
    policy = AdaptivePolicy() if policy is None else policy
    if not isinstance(policy, AdaptivePolicy):
        raise ValueError("policy must be AdaptivePolicy")
    recorder = _Recorder(records, policy, "EXACT_RESOURCE_REFINEMENT", on_certified, certified_layouts)
    evaluations, cache = [], {}
    best, best_cost = None, None

    def consider(layout):
        nonlocal best, best_cost
        identity = _structure_id(layout.root)
        if identity in cache:
            return
        if len(evaluations) >= policy.max_evaluations:
            recorder.stop_reason = "COMPLETE_CIRCUIT_EVALUATION_LIMIT"
            raise _BudgetExhausted(recorder.stop_reason)
        result = evaluate(layout)
        cost = _cost_key(result, layout)
        cache[identity] = cost
        summary = {"layout_id": layout.fingerprint, "structure_id": identity, "cost": None if cost is None else list(cost), "status": "INFEASIBLE_OR_UNCERTIFIED" if cost is None else "COMPLETE_CIRCUIT_COSTED"}
        if isinstance(result, dict):
            summary["callback_result"] = {key: result[key] for key in ("status", "reason", "candidate_id", "objective_native_gates", "peak_qubits", "classical_storage_bytes") if key in result}
        evaluations.append(summary)
        if isinstance(result, dict) and str(result.get("reason", "")).startswith("GLOBAL_"):
            recorder.stop_reason = str(result["reason"])
            raise _BudgetExhausted(recorder.stop_reason)
        if cost is not None and (best_cost is None or cost < best_cost):
            best, best_cost = layout, cost

    try:
        for supplied in initial_layouts:
            if not isinstance(supplied, LayoutSpec):
                raise ValueError("Initial refinement candidates must be LayoutSpec instances")
            layout = recorder.record(supplied.root, supplied.name, {"initial_layout": supplied.to_dict()})
            if layout is not None:
                consider(layout)
        for step in range(policy.refinement_steps):
            if best is None:
                break
            previous = best_cost
            seed = best
            for root, name, details in _neighbors(records, seed, policy):
                layout = recorder.record(root, name, dict(details, refinement_step=step))
                if layout is not None:
                    consider(layout)
                if len(recorder.layouts) >= policy.max_layouts:
                    break
            if best_cost == previous or len(recorder.layouts) >= policy.max_layouts:
                break
    except _BudgetExhausted as error:
        recorder.stop_reason = str(error)
    return recorder.finish(best, {"evaluations": evaluations, "evaluation_count": len(evaluations), "selection_basis": "callback complete-circuit cost; no local error proxy is used for acceptance"})
