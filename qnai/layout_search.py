from dataclasses import replace
from itertools import zip_longest
import math

from qnli_v3.adaptive import _adaptive_tree, _BudgetExhausted, _nodes
from qnli_v3.model import LayoutSpec, TreeSpec, build_snapshot, fit_predictor


def correction_summary(snapshot):
    stages = []
    for depth in range(snapshot.height + 1):
        frontier = [node for _, node in snapshot.frontier(depth)
                    if depth == snapshot.height or not node.is_leaf]
        models = [node.model for node in frontier if node.model is not None]
        maximum = max((node.m if node.model is None else
            min(node.m, node.model.e_high - node.model.e_low) for node in frontier), default=0)
        stages.append(dict(depth=depth, nodes=len(frontier), learned_nodes=len(models),
            maximum_correction_keys=maximum, binary_probe_rounds=maximum.bit_length(),
            minimum_error=min((model.e_low for model in models), default=None),
            maximum_error=max((model.e_high for model in models), default=None),
            minimum_fractional_bits=min((model.f for model in models), default=None),
            maximum_fractional_bits=max((model.f for model in models), default=None)))
    return stages


def _map(root, transform, depth=0):
    replacement = transform(root, depth)
    if replacement.children:
        replacement = replace(replacement, children=tuple(
            _map(child, transform, depth + 1) for child in replacement.children))
    return replacement


def _level(root, depth, learned, precision):
    return _map(root, lambda node, level: replace(node, learned=learned,
        precision=precision if learned else None) if level == depth else node)


def _collapse(root, depth, learned, precision):
    return _map(root, lambda node, level: TreeSpec(node.start, node.end,
        learned=learned, precision=precision if learned else None,
        max_window=node.max_window) if level == depth else node)


def _round_robin(iterators):
    for batch in zip_longest(*iterators):
        for proposal in batch:
            if proposal is not None:
                yield proposal


def search_type(policy):
    if policy == "certified-learned":
        from .certified_search import CertifiedLearnedSearch
        return CertifiedLearnedSearch
    if policy == "diverse":
        return DiverseSearch
    if policy == "provable":
        from .provable_search import ProvableSearch
        return ProvableSearch
    raise ValueError("Unknown layout-search policy")


class DiverseSearch:
    def __init__(self, records, config, policy, baseline, evaluate, *, save=None):
        self.records, self.config, self.policy = records, config, policy
        self.baseline, self.evaluate, self.save = baseline, evaluate, save
        self.proposals, self.seen, self.costed = [], {}, []
        self.model_fits = 0
        self.stop_reason = None
        self.fitted = {}
        self.resource_groups = {}

    def reserve_fits(self, count):
        if self.model_fits + count > self.policy.max_model_fits:
            raise _BudgetExhausted("MODEL_FIT_WORK_LIMIT")
        self.model_fits += count

    def best_model(self, table, owned):
        candidates = []
        for precision in self.policy.precision_choices:
            key = tuple(table), tuple(owned), precision
            if key not in self.fitted:
                self.reserve_fits(1)
                self.fitted[key] = fit_predictor(table, owned, precision,
                    precision_policy=self.policy.precision_policy)
            candidates.append(self.fitted[key])
        return min(candidates, key=lambda model: (min(model.m + 1,
            model.e_high - model.e_low + 1), model.numerator_width(self.records.key_width), model.f))

    def flush(self):
        if self.save is not None:
            self.save(self.report())

    def submit(self, root, source, details=None, supplied=None):
        from .crossover import fingerprint

        if len(self.proposals) >= self.policy.max_proposals:
            self.stop_reason = "PROPOSAL_WORK_LIMIT"
            return None
        identity = fingerprint(root.to_dict())
        entries = list(_nodes(root))
        row = dict(proposal_id=len(self.proposals), canonical_layout_identifier=identity,
            source=source, details=details or {}, status="GENERATED",
            phase="refinement" if source.startswith("refine_") else "generation",
            requested_learned_nodes=sum(node.learned is True for _, node in entries),
            learned_nodes=sum(node.learned is True for _, node in entries),
            tree_height=max((len(prefix) for prefix, _ in entries), default=0),
            node_count=len(entries), correction_bounds=None, operations=None,
            certification_status="NOT_ATTEMPTED", evaluation_status="NOT_EVALUATED")
        self.proposals.append(row)
        if identity in self.seen:
            row.update(status="DUPLICATE", reason="IDENTICAL_TREE_AND_MODEL_CHOICES",
                       duplicate_of=self.seen[identity])
            self.flush()
            return None
        self.seen[identity] = row["proposal_id"]
        if len(self.costed) >= self.policy.max_evaluations:
            row.update(status="OMITTED_EVALUATION_LIMIT", reason="COMPLETE_CIRCUIT_EVALUATION_LIMIT")
            self.flush()
            return None
        layout = LayoutSpec(root, name=source, policy=dict(generator="qnai.diverse.v1",
            proposal=row["details"]))
        self.flush()
        try:
            if supplied is None:
                self.reserve_fits(sum(1 for _, node in entries if node.learned is not False))
                snapshot = build_snapshot(self.records, config=self.config, layout=layout)
            else:
                snapshot = supplied
        except _BudgetExhausted as error:
            row.update(status="REJECTED_WORK_LIMIT", reason=str(error))
            self.flush()
            return None
        except (ValueError, OverflowError, RecursionError) as error:
            row.update(status="REJECTED_CERTIFICATE", reason=str(error), certification_status="FAIL")
            self.flush()
            return None
        row.update(status="CERTIFIED", certification_status="PASS",
            learned_nodes=sum(node.model is not None for node in snapshot.nodes),
            correction_bounds=correction_summary(snapshot))
        groups, summaries = [], []
        for depth in range(snapshot.height + 1):
            frontier = [node for _, node in snapshot.frontier(depth)
                        if depth == snapshot.height or not node.is_leaf]
            models = [node for node in frontier if node.model is not None]
            if not models:
                continue
            correction = lambda node: node.m if node.model is None else min(node.m,
                node.model.e_high - node.model.e_low)
            maximum = max((correction(node) for node in frontier), default=0)
            boundary = 1 << (maximum.bit_length() - 1) if maximum else 0
            fractional = max(node.model.f for node in models)
            blockers = tuple(node.prefix for node in frontier
                if boundary and correction(node) >= boundary and node.is_leaf and node.m > 1)
            width_outliers = tuple(node.prefix for node in models if node.model.f == fractional)
            unproductive = tuple(node.prefix for node in models
                if correction(node).bit_length() == node.m.bit_length())
            groups.extend((dict(depth=depth, reason=reason, prefixes=prefixes)
                for reason, prefixes in (("maximum_correction_round", blockers),
                    ("maximum_fractional_precision", width_outliers),
                    ("no_local_probe_round_reduction", unproductive)) if prefixes))
            summaries.append(dict(depth=depth, correction_round_blockers=len(blockers),
                maximum_precision_models=len(width_outliers),
                models_without_local_round_reduction=len(unproductive)))
        self.resource_groups[identity] = groups
        row["resource_bottlenecks"] = summaries
        self.flush()
        try:
            result = self.evaluate(layout, snapshot)
        except (ValueError, OverflowError, RecursionError) as error:
            row.update(status="REJECTED_VALIDATION_OR_ACCOUNTING", reason=str(error),
                evaluation_status="FAILED")
            self.flush()
            raise
        row.update(result, evaluation_status="COMPLETE_CIRCUIT_COSTED")
        self.costed.append((layout, result))
        self.flush()
        return layout

    def _seed_proposals(self):
        root, height = self.baseline.layout.root, self.baseline.height
        precision = self.config.precisions[0]
        yield _level(root, height, True, precision), "learned_leaf_cohort", dict(depth=height)
        yield _level(root, 0, True, precision), "learned_internal_cohort", dict(depth=0)
        if height > 1:
            yield _level(root, height - 1, True, precision), "learned_internal_cohort", dict(depth=height - 1)
            yield _collapse(root, height - 1, True, precision), "learned_subtree_collapse", dict(depth=height - 1)
        try:
            adaptive = _adaptive_tree(self, 0, self.records.n,
                (0, (1 << self.records.key_width) - 1), 0, "balanced")
            yield adaptive, "data_dependent_split_refit", dict(partition="balanced")
        except _BudgetExhausted as error:
            self._record_construction_failure("data_dependent_split_refit", str(error))
        if height > 1:
            yield _collapse(root, height - 1, False, precision), "separator_subtree_collapse", dict(depth=height - 1)
        for depth in reversed(range(max(0, height - 1))):
            yield _collapse(root, depth, True, precision), "learned_subtree_collapse", dict(depth=depth)
            yield _level(root, depth, True, precision), "learned_internal_cohort", dict(depth=depth)
        yield _map(root, lambda node, depth: replace(node, learned=True,
            precision=precision)), "balanced_learned_seed", {}
        for strategy in ("gaps", "residual"):
            try:
                adaptive = _adaptive_tree(self, 0, self.records.n,
                    (0, (1 << self.records.key_width) - 1), 0, strategy)
                yield adaptive, "data_dependent_split_refit", dict(partition=strategy)
            except _BudgetExhausted as error:
                self._record_construction_failure("data_dependent_split_refit", str(error))

    def _record_construction_failure(self, source, reason):
        if len(self.proposals) >= self.policy.max_proposals:
            self.stop_reason = "PROPOSAL_WORK_LIMIT"
            return
        self.proposals.append(dict(proposal_id=len(self.proposals), source=source,
            status="REJECTED_WORK_LIMIT", reason=reason, canonical_layout_identifier=None,
            learned_nodes=None, requested_learned_nodes=None, tree_height=None,
            node_count=None, correction_bounds=None, operations=None,
            certification_status="NOT_COMPLETED", evaluation_status="NOT_EVALUATED"))
        self.flush()

    def _neighbors(self, layout):
        root, precision = layout.root, self.config.precisions[0]
        entries = list(_nodes(root))
        height = max((len(prefix) for prefix, _ in entries), default=0)

        def cohorts():
            for depth in reversed(range(height + 1)):
                nodes = [node for prefix, node in entries if len(prefix) == depth]
                for enabled in (False, True):
                    if all(node.learned is enabled for node in nodes):
                        continue
                    yield _level(root, depth, enabled, precision), "refine_level_cohort", dict(depth=depth, learned=enabled)

        def collapses():
            for depth in reversed(range(height)):
                for enabled in (True, False):
                    yield _collapse(root, depth, enabled, precision), "refine_subtree_collapse", dict(depth=depth, learned=enabled)

        def splits():
            for depth in reversed(range(height + 1)):
                def split(node, level):
                    if level != depth or node.children or node.end - node.start <= self.policy.leaf_capacity:
                        return node
                    size = node.end - node.start
                    count = min(size, self.policy.fallback_fanout)
                    edges = [node.start + size * i // count for i in range(count + 1)]
                    children = tuple(TreeSpec(a, b, learned=False) for a, b in zip(edges, edges[1:]))
                    return replace(node, children=children)
                yield _map(root, split), "refine_leaf_split_cohort", dict(depth=depth)

        def regions():
            for depth in reversed(range(1, height + 1)):
                level = [(prefix, node) for prefix, node in entries if len(prefix) == depth]
                if len(level) < 2:
                    continue
                midpoint = len(level) // 2
                for label, region in (("left", level[:midpoint]), ("right", level[midpoint:])):
                    for enabled in (False, True):
                        spans = {(node.start, node.end) for _, node in region}
                        changed = _map(root, lambda node, level: replace(node,
                            learned=enabled, precision=precision if enabled else None)
                            if (node.start, node.end) in spans else node)
                        yield changed, "refine_contiguous_model_cohort", dict(depth=depth,
                            region=label, learned=enabled, cohort_nodes=len(region))

        def bottlenecks():
            from .crossover import fingerprint
            identity = fingerprint(root.to_dict())
            by_prefix = dict(entries)
            for group in self.resource_groups.get(identity, []):
                prefixes = group["prefixes"]
                spans = {(by_prefix[prefix].start, by_prefix[prefix].end) for prefix in prefixes}
                if group["reason"] == "maximum_correction_round":
                    def split_blocker(node, level):
                        if (node.start, node.end) not in spans:
                            return node
                        size = node.end - node.start
                        count = min(size, self.policy.fallback_fanout)
                        edges = [node.start + size * i // count for i in range(count + 1)]
                        return replace(node, learned=False, precision=None,
                            children=tuple(TreeSpec(a, b, learned=False) for a, b in zip(edges, edges[1:])))
                    yield _map(root, split_blocker), "refine_correction_bottleneck_split", dict(
                        depth=group["depth"], reason=group["reason"], cohort_nodes=len(prefixes))
                changed = _map(root, lambda node, level: replace(node, learned=False,
                    precision=None) if (node.start, node.end) in spans else node)
                yield changed, "refine_resource_bottleneck_predictors", dict(
                    depth=group["depth"], reason=group["reason"], cohort_nodes=len(prefixes))

        return _round_robin([bottlenecks(), cohorts(), collapses(), regions(), splits()])

    def _parents(self):
        feasible = [(layout, result) for layout, result in self.costed if result["status"] == "FEASIBLE"]
        ordered = sorted(feasible, key=lambda pair: (pair[1]["objective_native_gates"],
            pair[1]["peak_qubits"], pair[1]["canonical_layout_identifier"]))
        selected, covered = [], set()
        priority = ordered[:1]
        for predicate in (lambda result: result["learned_nodes"] > 0,
                          lambda result: result["learned_nodes"] > 1,
                          lambda result: result["learned_nodes"] > 0 and result["tree_height"] < self.baseline.height):
            match = next((pair for pair in ordered if predicate(pair[1])), None)
            if match is not None and all(match[0] is not pair[0] for pair in priority):
                priority.append(match)
        ordered = priority + [pair for pair in ordered if all(pair[0] is not prior[0] for prior in priority)]
        for layout, result in ordered:
            family = (result["tree_height"], bool(result["learned_nodes"]), layout.name)
            if family not in covered:
                selected.append(layout)
                covered.add(family)
        width = max(4, math.isqrt(self.policy.max_evaluations))
        return selected[:width]

    def run(self):
        self.submit(self.baseline.layout.root, "separator_fallback", supplied=self.baseline)
        seeds = self._seed_proposals()
        target = min(self.policy.max_evaluations, 7)
        while len(self.costed) < target:
            try:
                root, source, details = next(seeds)
            except StopIteration:
                break
            self.submit(root, source, details)
            if self.stop_reason is not None:
                break
        for step in range(self.policy.refinement_steps):
            if len(self.costed) >= self.policy.max_evaluations or self.stop_reason is not None:
                break
            parents = self._parents()
            iterators = []
            def neighborhood(parent, parent_id):
                for root, source, details in self._neighbors(parent):
                    yield root, source, dict(details, parent_layout=parent_id, refinement_step=step)
            for parent in parents:
                parent_id = next(result["canonical_layout_identifier"] for layout, result in self.costed if layout is parent)
                iterators.append(neighborhood(parent, parent_id))
            remaining = self.policy.max_evaluations - len(self.costed)
            round_target = len(self.costed) + max(1, (remaining + self.policy.refinement_steps - step - 1) // (self.policy.refinement_steps - step))
            for root, source, details in _round_robin(iterators):
                self.submit(root, source, details)
                if len(self.costed) >= round_target or self.stop_reason is not None:
                    break
        if len(self.costed) < self.policy.max_evaluations and self.stop_reason is None:
            for root, source, details in seeds:
                self.submit(root, source, details)
                if len(self.costed) >= self.policy.max_evaluations or self.stop_reason is not None:
                    break
        if self.stop_reason is None:
            self.stop_reason = ("COMPLETE_CIRCUIT_EVALUATION_LIMIT" if len(self.costed) >= self.policy.max_evaluations
                else "SEARCH_SPACE_EXHAUSTED_WITH_MODEL_FIT_REJECTIONS"
                if any(row.get("reason") == "MODEL_FIT_WORK_LIMIT" for row in self.proposals)
                else "SEARCH_NEIGHBORHOODS_EXHAUSTED")
        self.flush()
        return self.report()

    def report(self):
        return dict(format="qnai.diverse_search.v1", policy=self.policy.to_dict(), proposals=self.proposals,
            proposal_count=len(self.proposals), model_fit_evaluations=self.model_fits,
            certified_layout_count=sum(row["certification_status"] == "PASS" for row in self.proposals),
            evaluation_count=len(self.costed), stop_reason=self.stop_reason,
            selection_basis="Complete point and range circuits, including memory selection and cleanup",
            refinement_basis="Round-robin neighborhoods of diverse parents ranked by complete quantum circuit cost",
            scope="Finite heuristic search. Learned placement is optional and separator fallback remains eligible.")
