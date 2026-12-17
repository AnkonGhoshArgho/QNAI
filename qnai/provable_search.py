from dataclasses import replace
import math
import time

from qnli_v3.adaptive import _BudgetExhausted, _nodes
from qnli_v3.model import LayoutSpec, TreeSpec, build_snapshot

from .layout_search import DiverseSearch, _map, _round_robin, correction_summary
from .resource_bounds import ResourceModel, interval, resource_certificate, validate_actual
from .resource_refinement import coordinated_proposals, digest, stage_plans


class ProvableSearch(DiverseSearch):
    def __init__(self, records, config, policy, baseline, evaluate, *, save=None,
                 max_qubits=None, max_native_gates=0, bound_analysis_limit=None,
                 lookahead=None, exploration_interval=4, learned_allowed=True):
        super().__init__(records, config, policy, baseline, evaluate, save=save)
        self.resource_model = ResourceModel(records, epsilon=config.epsilon)
        self.max_qubits, self.max_native_gates = max_qubits, max_native_gates
        self.bound_limit = policy.max_proposals if bound_analysis_limit is None else bound_analysis_limit
        self.lookahead = max(4, 2 * math.isqrt(policy.max_evaluations)) if lookahead is None else lookahead
        if self.bound_limit < 0 or self.lookahead < 1 or exploration_interval < 1:
            raise ValueError("Invalid analysis, lookahead or exploration budget")
        self.exploration_interval, self.learned_allowed = exploration_interval, learned_allowed
        self.pending, self.snapshots, self.bounds, self.layouts, self.actuals = [], {}, {}, {}, {}
        self.families = set()
        self.started = time.perf_counter()
        self.bound_validations = self.false_certifications = 0
        self.fit_seconds = 0.0
        self.evaluation_seconds = 0.0

    def submit(self, root, source, details=None, supplied=None, evaluate_now=False):
        if not self.learned_allowed:
            root = _map(root, lambda node, depth: replace(node, learned=False, precision=None))
        if len(self.proposals) >= self.policy.max_proposals:
            self.stop_reason = "PROPOSAL_WORK_LIMIT"
            return None
        identity = digest(root.to_dict())
        entries = list(_nodes(root))
        row = dict(proposal_id=len(self.proposals), canonical_layout_identifier=identity,
            source=source, details=details or {}, phase="refinement" if source.startswith("refine_") else "generation",
            status="GENERATED", certification_status="NOT_ATTEMPTED", evaluation_status="NOT_EVALUATED",
            tree_height=max((len(prefix) for prefix, node in entries), default=0), node_count=len(entries),
            requested_learned_nodes=sum(node.learned is True for prefix, node in entries),
            learned_nodes=None, correction_bounds=None, operations=None)
        self.proposals.append(row)
        if identity in self.seen:
            row.update(status="DUPLICATE", reason="IDENTICAL_TREE_AND_MODEL_CHOICES",
                       duplicate_of=self.seen[identity])
            self.flush()
            return None
        self.seen[identity] = row["proposal_id"]
        layout = LayoutSpec(root, name=source, policy=dict(generator="qnai.provable.v1",
            proposal=row["details"], learned_allowed=self.learned_allowed))
        fit_start = time.perf_counter()
        try:
            if supplied is None:
                self.reserve_fits(sum(node.learned is not False for prefix, node in entries))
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
        finally:
            row["fitting_and_certification_seconds"] = time.perf_counter() - fit_start
            self.fit_seconds += row["fitting_and_certification_seconds"]
        row.update(status="CERTIFIED_PENDING", certification_status="PASS",
            learned_nodes=sum(node.model is not None for node in snapshot.nodes),
            correction_bounds=correction_summary(snapshot))
        if self.resource_model.analyses < self.bound_limit:
            bounds = self.resource_model.analyze(snapshot)
        else:
            bounds = dict(status="BOUND_ANALYSIS_LIMIT", reason="Explicit bound-analysis budget exhausted",
                          objective=interval(), operations={}, stages=[], pre_full_evaluation=True)
        parent_id = row["details"].get("parent_layout")
        if parent_id is None and self.costed:
            parent_id = self.costed[0][1]["canonical_layout_identifier"]
        reference = self.actuals.get(parent_id, self.bounds.get(parent_id))
        certificate = resource_certificate(bounds, reference, reference_id=parent_id,
            max_qubits=self.max_qubits, max_native_gates=self.max_native_gates)
        row.update(prediction=dict({key: value for key, value in bounds.items() if key not in ("stages", "context")},
                                   stage_ids=[stage["stage_id"] for stage in bounds["stages"]]),
            resource_certificate=certificate, reference_fully_evaluated=parent_id in self.actuals,
            prediction_completed_before_full_evaluation=True)
        if bounds["stages"] and row["details"].get("parent_stage") is not None:
            row["recomputed_stage_buckets"] = [
                dict(stage_id=stage["stage_id"], depth=stage["plan"]["depth"],
                     terminal=stage["plan"]["terminal"], rounds=stage["plan"]["binary_probe_rounds"],
                     widths=stage["plan"]["widths"]) for stage in bounds["stages"]]
            row["target_achievement_scope"] = "Actual new frontiers listed; no prefix-only stage alignment assumed"
        self.snapshots[identity], self.bounds[identity], self.layouts[identity] = snapshot, bounds, layout
        self.pending.append(identity)
        self.flush()
        if evaluate_now:
            self._evaluate(identity, "MATCHED_INITIAL_COVERAGE")
        return layout

    def _row(self, identity):
        return self.proposals[self.seen[identity]]

    def _family(self, identity):
        row = self._row(identity)
        return row["source"], row["tree_height"], (row["learned_nodes"] or 0).bit_length()

    def _evaluate(self, identity, scheduling_reason):
        if len(self.costed) >= self.policy.max_evaluations:
            return
        row = self._row(identity)
        started = time.perf_counter()
        result = self.evaluate(self.layouts[identity], self.snapshots[identity])
        row["complete_evaluation_seconds"] = time.perf_counter() - started
        self.evaluation_seconds += row["complete_evaluation_seconds"]
        try:
            validate_actual(self.bounds[identity], result)
        except AssertionError:
            self.false_certifications += 1
            row.update(status="FAILED_UNSOUND_BOUND", evaluation_status="FAILED", actual=result)
            self.flush()
            raise
        if self.bounds[identity]["status"] == "CERTIFIED_EXACT_GATE_LEDGER":
            self.bound_validations += 1
        parent_id = row["resource_certificate"]["reference_id"]
        parent = self.actuals.get(parent_id)
        row.update(result, evaluation_status="COMPLETE_CIRCUIT_COSTED",
            scheduling_reason=scheduling_reason, actual_objective=result["objective_native_gates"],
            actual_parent_saving=None if parent is None else
                parent["objective_native_gates"] - result["objective_native_gates"],
            actual_feasibility=result["status"],
            bound_validation="PASS" if self.bounds[identity]["status"] == "CERTIFIED_EXACT_GATE_LEDGER" else "NOT_CERTIFIED",
            prediction_completed_before_full_evaluation=True)
        self.actuals[identity] = result
        self.costed.append((self.layouts[identity], result))
        self.pending.remove(identity)
        self.families.add(self._family(identity))
        self.flush()

    def _choose(self):
        incumbent = min((result for layout, result in self.costed if result["status"] == "FEASIBLE"),
                        key=lambda row: (row["objective_native_gates"], row["peak_qubits"],
                                         row["canonical_layout_identifier"]), default=None)
        priority = {}
        for identity in self.pending:
            certificate = resource_certificate(self.bounds[identity], incumbent,
                reference_id=None if incumbent is None else incumbent["canonical_layout_identifier"],
                max_qubits=self.max_qubits, max_native_gates=self.max_native_gates)
            self._row(identity)["incumbent_certificate_at_scheduling"] = certificate
            status = certificate["status"]
            saving = certificate["savings"]["lower"]
            upper = self.bounds[identity]["objective"]["upper"]
            priority[identity] = (certificate["feasibility"] == "PROVEN_INFEASIBLE",
                0 if status == "PROVEN_GATE_IMPROVEMENT" else 1 if status in ("UNDECIDED", "UNSUPPORTED") else 2,
                -(saving or 0), math.inf if upper is None else upper, self.seen[identity])
        if len(self.costed) % self.exploration_interval == self.exploration_interval - 1:
            choices = sorted(self.pending, key=lambda i: (self._family(i) in self.families, self.seen[i]))
            return choices[0], "RESERVED_STRUCTURAL_EXPLORATION"
        return min(self.pending, key=priority.__getitem__), "CERTIFIED_SAVINGS_THEN_UNDECIDED"

    def _neighbors(self, layout):
        identity = digest(layout.root.to_dict())
        snapshot = self.snapshots[identity]
        ledgers = self.bounds[identity]["stages"]
        return _round_robin([coordinated_proposals(snapshot, layout.root, self.policy, ledgers),
                             super()._neighbors(layout)])

    def _separator_seeds(self):
        root = self.baseline.layout.root
        for depth in reversed(range(self.baseline.height + 1)):
            yield _map(root, lambda node, level: TreeSpec(node.start, node.end, learned=False)
                       if level == depth else node), "separator_collapse", dict(depth=depth)
        size = self.records.n
        for exponent in range(1, min(size, self.policy.fallback_fanout).bit_length() + 1):
            count = min(size, self.policy.fallback_fanout, 1 << exponent)
            if count < 2:
                continue
            edges = [size * i // count for i in range(count + 1)]
            candidate = TreeSpec(0, size, learned=False,
                children=tuple(TreeSpec(a, b, learned=False) for a, b in zip(edges, edges[1:])))
            yield candidate, "separator_repartition", dict(children=count)

    def run(self):
        self.submit(self.baseline.layout.root, "separator_fallback", supplied=self.baseline, evaluate_now=True)
        seeds = self._seed_proposals() if self.learned_allowed else self._separator_seeds()
        target = min(self.policy.max_evaluations, 7)
        while len(self.costed) < target and self.stop_reason is None:
            try:
                root, source, details = next(seeds)
            except StopIteration:
                break
            self.submit(root, source, details, evaluate_now=True)
        for step in range(self.policy.refinement_steps):
            if len(self.costed) >= self.policy.max_evaluations:
                break
            parents = self._parents()
            iterators = []
            for parent in parents:
                parent_id = digest(parent.root.to_dict())
                def neighbors(layout=parent, identity=parent_id):
                    for root, source, details in self._neighbors(layout):
                        yield root, source, dict(details, parent_layout=identity, refinement_step=step)
                iterators.append(neighbors())
            proposals = iter(_round_robin(iterators))
            exhausted = False
            remaining = self.policy.max_evaluations - len(self.costed)
            step_target = len(self.costed) + max(1,
                (remaining + self.policy.refinement_steps - step - 1) // (self.policy.refinement_steps - step))
            while len(self.costed) < step_target:
                while len(self.pending) < self.lookahead and not exhausted and self.stop_reason is None:
                    try:
                        root, source, details = next(proposals)
                    except StopIteration:
                        exhausted = True
                        break
                    self.submit(root, source, details)
                if not self.pending:
                    break
                identity, reason = self._choose()
                self._evaluate(identity, reason)
        if len(self.costed) < self.policy.max_evaluations and self.stop_reason is None:
            for root, source, details in seeds:
                self.submit(root, source, details, evaluate_now=True)
                if len(self.costed) >= self.policy.max_evaluations or self.stop_reason is not None:
                    break
        for identity in self.pending:
            self._row(identity).update(status="CERTIFIED_NOT_FULLY_EVALUATED",
                reason="COMPLETE_EVALUATION_BUDGET_OR_FINITE_SEARCH",
                skipped_scope="No global subtree pruning claim; remains a potential search intermediate")
        if self.stop_reason is None:
            self.stop_reason = "COMPLETE_CIRCUIT_EVALUATION_LIMIT" if len(self.costed) >= self.policy.max_evaluations else "FINITE_SEARCH_OR_FITTING_LIMIT"
        self.flush()
        return self.report()

    def report(self):
        counts = {}
        for row in self.proposals:
            status = row.get("resource_certificate", {}).get("status", "NOT_ANALYZED")
            counts[status] = counts.get(status, 0) + 1
        return dict(format="qnai.provable_search.v2", compiled_identity_format="qnai.compiled_stage_identity.v2",
            policy=self.policy.to_dict(),
            proposals=self.proposals, proposal_count=len(self.proposals),
            model_fit_evaluations=self.model_fits, evaluation_count=len(self.costed),
            certified_layout_count=sum(row["certification_status"] == "PASS" for row in self.proposals),
            stop_reason=self.stop_reason, bound_analysis_limit=self.bound_limit,
            lookahead=self.lookahead, exploration_interval=self.exploration_interval,
            learned_allowed=self.learned_allowed, certificate_status_counts=counts,
            bound_validations=self.bound_validations, false_certifications=self.false_certifications,
            resource_model=self.resource_model.report(), stage_registry=self.resource_model.fragments,
            fitting_and_certification_seconds=self.fit_seconds,
            complete_evaluation_seconds=self.evaluation_seconds,
            elapsed_seconds=time.perf_counter() - self.started,
            selection_basis="Full point/range evaluator only; certificates schedule work but never accept a layout",
            scope="Finite search; no global optimum, no guarantee versus diverse at equal budget, unknown peak bounds",
            guarantee="No-worse gate objective only when a feasible matched fallback was evaluated and included")
