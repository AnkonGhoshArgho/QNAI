from dataclasses import replace
import math
import time

from qnli_v3.adaptive import _BudgetExhausted
from qnli_v3.model import BuilderConfig, LayoutSpec, Predictor, Snapshot, TreeSpec, build_snapshot

from .layout_search import DiverseSearch, _map, _round_robin
from .provable_search import ProvableSearch
from .resource_bounds import ResourceModel, interval, resource_certificate, validate_actual
from .resource_refinement import coordinated_proposals, correction_bound, digest, stage_plans
from .bucket_fit import fit_bucket


def candidate_identity(snapshot):
    return digest(dict(root=snapshot.root.to_dict(), path_widths=snapshot.path_widths))


def with_models(snapshot, replacements, family="regression"):
    nodes = []
    specs = {}
    original_specs = {}
    def index(spec, prefix=()):
        original_specs[prefix] = spec
        for i, child in enumerate(spec.children):
            index(child, prefix + (i,))
    if snapshot.layout is not None:
        index(snapshot.layout.root)
    def visit(node):
        children = tuple(visit(child) for child in node.children)
        model = replacements.get(node.prefix, node.model)
        if model is not None and (model.owned != node.owned or model.m != node.m or not model.certify(node.table)):
            raise ValueError("Inserted predictor fails exact frozen all-threshold certification")
        changed = replace(node, children=children, model=model)
        nodes.append(changed)
        specs[node.prefix] = TreeSpec(node.start, node.end, tuple(specs[c.prefix] for c in children),
            learned=model is not None, precision=None if model is None else model.f,
            max_window=None if node.prefix not in original_specs else original_specs[node.prefix].max_window)
        return changed
    root = visit(snapshot.root)
    config = replace(snapshot.config, precision_policy="fixed") if family == "bucket" else snapshot.config
    layout = LayoutSpec(specs[()], name="certified_model_intervention", policy=dict(
        predictor_family=family, coefficient_coordinates="absolute",
        model_provenance={"/".join(map(str, node.prefix)): node.model.to_dict()
                          for node in nodes if node.model is not None}))
    changed = replace(snapshot, root=root, nodes=tuple(sorted(nodes, key=lambda n: (len(n.prefix), n.prefix))),
                      config=config, layout=layout, learned=any(node.model is not None for node in nodes))
    return Snapshot.from_dict(changed.to_dict())


def replay_candidate(records, replay):
    root = TreeSpec.from_dict(replay["root"])
    config = BuilderConfig.from_dict(replay["config"])
    exact_root = _map(root, lambda node, level: replace(node, learned=False, precision=None, max_window=None))
    exact = build_snapshot(records, config=replace(config, max_window=None),
                           layout=LayoutSpec(exact_root, name="compact_replay"))
    exact = replace(exact, config=config, layout=LayoutSpec(root, name="compact_replay_contract"))
    models = {tuple(map(int, prefix.split("/"))) if prefix else (): Predictor(**values)
              for prefix, values in replay["models"].items()}
    return with_models(exact, models, family="bucket")


def compact_stage(stage):
    plan = dict(stage["plan"])
    plan.pop("required_actions", None)
    plan["frontier"] = [{key: row[key] for key in ("node_id", "node_prefix", "correction_bound",
        "learned", "encoded_catalog_address")} for row in plan["frontier"]]
    return dict(stage, plan=plan, ledger_scope="Compact replay certificate; full diagnostics regenerated from frozen candidate")


class CertifiedLearnedSearch(DiverseSearch):
    def __init__(self, records, config, policy, baseline, evaluate, *, save=None, max_qubits=None,
                 max_native_gates=0, bound_analysis_limit=None, lookahead=None, learned_allowed=True,
                 separator_budget=None, fixed_topology=False, fitter_mode="bucket", cap_aware=True,
                 exploration_interval=4):
        super().__init__(records, config, policy, baseline, evaluate, save=save)
        if fitter_mode not in ("regression", "bucket"):
            raise ValueError("Unknown certified fitter")
        self.fitter_mode, self.fixed_topology, self.cap_aware = fitter_mode, fixed_topology, cap_aware
        self.max_qubits, self.max_native_gates, self.learned_allowed = max_qubits, max_native_gates, learned_allowed
        self.separator_budget = (1 if fixed_topology else max(1, policy.max_evaluations // 2)) if separator_budget is None else separator_budget
        if not 1 <= self.separator_budget <= policy.max_evaluations:
            raise ValueError("Separator allocation must lie within the total evaluation budget")
        self.lookahead = max(2, math.isqrt(policy.max_evaluations)) if lookahead is None else lookahead
        self.bound_limit = policy.max_proposals if bound_analysis_limit is None else bound_analysis_limit
        if self.lookahead < 1 or self.bound_limit < 0:
            raise ValueError("Invalid certified-search work limits")
        self.resource_model = ResourceModel(records, epsilon=config.epsilon, max_fragments=32,
                                            max_fragment_rows=50000)
        self.snapshots, self.bounds, self.actuals, self.pending = {}, {}, {}, []
        self.started = time.perf_counter()
        self.fit_seconds = self.evaluation_seconds = 0.0
        self.bound_validations = self.false_certifications = 0
        self.phase_counts = {}
        self.parent_generations = []
        self.bucket_fits = {}
        self.constraint_trials = self.constraint_pairs = self.constant_rejections = 0
        self.stage_archive = {}
        self.snapshot_evictions = self.snapshot_replays = 0
        self.audit_write_seconds = 0.0
        self.materialization_seconds = self.candidate_plan_seconds = self.cohort_verification_seconds = 0.0

    def _fit_account(self, kind, count):
        name = {"trials": "constraint_trials", "pairs": "constraint_pairs", "constants": "constant_rejections"}[kind]
        setattr(self, name, getattr(self, name) + count)

    def flush(self):
        if self.save is not None:
            started = time.perf_counter()
            value = self.report()
            value.pop("stage_registry", None)
            value["stage_registry_scope"] = "Deduplicated registry included once in final report"
            self.save(value)
            self.audit_write_seconds += time.perf_counter() - started

    def _snapshot(self, identity):
        if identity not in self.snapshots:
            self.snapshots[identity] = replay_candidate(self.records, self._row(identity)["replay"])
            if candidate_identity(self.snapshots[identity]) != identity:
                raise AssertionError("Compact candidate replay changed frozen circuit identity")
            self.snapshot_replays += 1
        return self.snapshots[identity]

    def _record(self, source, details, phase):
        if len(self.proposals) >= self.policy.max_proposals:
            self.stop_reason = "PROPOSAL_WORK_LIMIT"
            return None
        row = dict(proposal_id=len(self.proposals), source=source, details=details, phase=phase,
            family=source,
            status="GENERATED", certification_status="NOT_ATTEMPTED", evaluation_status="NOT_EVALUATED",
            canonical_layout_identifier=None, learned_nodes=None, operations=None, correction_bounds=None)
        self.proposals.append(row)
        return row

    def _submit(self, snapshot, source, details, phase):
        row = self._record(source, details, phase)
        if row is None:
            return
        identity = candidate_identity(snapshot)
        row["canonical_layout_identifier"] = identity
        if identity in self.seen:
            row.update(status="DUPLICATE", reason="IDENTICAL_FROZEN_MODELS_AND_TOPOLOGY", duplicate_of=self.seen[identity])
            return
        self.seen[identity] = row["proposal_id"]
        planned = time.perf_counter()
        plans = stage_plans(snapshot)
        self.candidate_plan_seconds += time.perf_counter() - planned
        row.update(certification_status="PASS", status="CERTIFIED_PENDING",
            tree_height=snapshot.height, node_count=len(snapshot.nodes),
            learned_nodes=sum(node.model is not None for node in snapshot.nodes),
            correction_bounds=[dict(stage_id=p["stage_id"], depth=p["depth"], terminal=p["terminal"],
                rounds=p["binary_probe_rounds"], maximum=p["maximum_correction_keys"], widths=p["widths"],
                common_fractional_precision=p["common_fractional_precision"], blockers=p["blockers"])
                for p in plans], replay=dict(root=snapshot.layout.root.to_dict(),
                    models={"/".join(map(str, n.prefix)): n.model.to_dict() for n in snapshot.nodes if n.model},
                    config=snapshot.config.to_dict()))
        bounds = (self.resource_model.analyze(snapshot) if self.resource_model.analyses < self.bound_limit else
            dict(status="BOUND_ANALYSIS_LIMIT", objective=interval(), operations={}, stages=[], pre_full_evaluation=True))
        parent = details.get("parent_layout")
        row.update(prediction={**{k: v for k, v in bounds.items() if k not in ("stages", "context")},
                               "stage_ids": [s["stage_id"] for s in bounds["stages"]]},
            resource_certificate=resource_certificate(bounds, self.actuals.get(parent), reference_id=parent,
                max_qubits=self.max_qubits, max_native_gates=self.max_native_gates),
            prediction_completed_before_full_evaluation=True)
        if parent in self.bounds and bounds["stages"]:
            old = self.bounds[parent]
            row["intervention_delta"] = dict(old_stage_sum=sum(s["native_gates"] for s in old["stages"]),
                new_stage_sum=sum(s["native_gates"] for s in bounds["stages"]),
                old_stages=[dict(depth=s["plan"]["depth"], rounds=s["plan"]["binary_probe_rounds"],
                    widths=s["plan"]["widths"], components=s["components"]) for s in old["stages"]],
                new_stages=[dict(depth=s["plan"]["depth"], rounds=s["plan"]["binary_probe_rounds"],
                    widths=s["plan"]["widths"], components=s["components"]) for s in bounds["stages"]])
        compacted = [compact_stage(s) for s in bounds["stages"]]
        for stage in compacted:
            self.stage_archive[stage["stage_id"]] = stage
        self.snapshots[identity] = snapshot
        self.bounds[identity] = dict(bounds, stages=compacted,
            full_certificate_reference=bounds.get("certificate_id"), stage_payload_scope="Compact replay references")
        self.pending.append(identity)

    def _row(self, identity):
        return self.proposals[self.seen[identity]]

    def _evaluate(self, identity):
        if len(self.costed) >= self.policy.max_evaluations:
            return
        row = self._row(identity)
        snapshot = self._snapshot(identity)
        started = time.perf_counter()
        actual = self.evaluate(snapshot.layout, snapshot)
        self.evaluation_seconds += time.perf_counter() - started
        try:
            validate_actual(self.bounds[identity], actual)
        except AssertionError:
            self.false_certifications += 1
            row.update(status="FAILED_UNSOUND_BOUND", evaluation_status="FAILED", actual=actual)
            self.flush()
            raise
        self.bound_validations += int(self.bounds[identity]["status"] == "CERTIFIED_EXACT_GATE_LEDGER")
        row.update(actual, evaluation_status="COMPLETE_CIRCUIT_COSTED", actual_objective=actual["objective_native_gates"],
                   actual_feasibility=actual["status"], bound_validation="PASS" if
                   self.bounds[identity]["status"] == "CERTIFIED_EXACT_GATE_LEDGER" else "NOT_CERTIFIED")
        self.actuals[identity] = actual
        self.costed.append((snapshot.layout, actual))
        self.pending.remove(identity)
        self.phase_counts[row["phase"]] = self.phase_counts.get(row["phase"], 0) + 1
        self.flush()

    def _choose(self):
        def key(identity):
            bounds = self.bounds[identity]
            qubits = max((r["peak_qubits"]["lower"] for r in bounds["operations"].values()), default=0)
            impossible = self._row(identity)["resource_certificate"]["feasibility"] == "PROVEN_INFEASIBLE"
            return (impossible if self.cap_aware else False,
                    bounds["objective"]["upper"] if bounds["objective"]["upper"] is not None else math.inf,
                    qubits, self.seen[identity])
        learned = [i for i in self.pending if self._row(i)["learned_nodes"]]
        if getattr(self, "reserved_learned_evaluation", False) and learned:
            self.reserved_learned_evaluation = False
            return min(learned, key=key)
        return min(self.pending, key=key)

    def _separator_variants(self, snapshot):
        root = snapshot.layout.root
        for changed, source, details in coordinated_proposals(snapshot, root, self.policy,
                                                             self.bounds[candidate_identity(snapshot)]["stages"]):
            yield _map(changed, lambda node, level: replace(node, learned=False, precision=None)), source, details

    def _build(self, root, source, details, phase):
        started = time.perf_counter()
        try:
            snapshot = build_snapshot(self.records, config=self.config,
                                      layout=LayoutSpec(root, name=source))
        except (ValueError, OverflowError, RecursionError) as error:
            row = self._record(source, details, phase)
            if row is not None:
                row.update(status="REJECTED_CERTIFICATE", reason=str(error), certification_status="FAIL")
            return
        self.materialization_seconds += time.perf_counter() - started
        self._submit(snapshot, source, details, phase)

    def _fill(self, iterator, target, phase_proposal_limit=None):
        exhausted = False
        while len(self.costed) < target:
            while len(self.pending) < self.lookahead and not exhausted and self.stop_reason is None:
                if phase_proposal_limit is not None and len(self.proposals) >= phase_proposal_limit:
                    exhausted = True
                    break
                try:
                    action = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                action()
            if not self.pending:
                break
            self._evaluate(self._choose())

    def _beam(self):
        rows = sorted((r for r in self.actuals.values() if r["status"] == "FEASIBLE"),
                      key=lambda r: (r["objective_native_gates"], r["peak_qubits"], r["canonical_layout_identifier"]))
        pareto = [r for r in rows if not any(s["objective_native_gates"] <= r["objective_native_gates"] and
            s["peak_qubits"] <= r["peak_qubits"] and (s["objective_native_gates"] < r["objective_native_gates"] or
            s["peak_qubits"] < r["peak_qubits"]) for s in rows)]
        priority = rows[:1]
        if rows:
            lowest_qubits = min(rows, key=lambda r: (r["peak_qubits"], r["objective_native_gates"], r["canonical_layout_identifier"]))
            if lowest_qubits not in priority:
                priority.append(lowest_qubits)
        for learned in (False, True):
            match = next((r for r in rows if bool(r["learned_nodes"]) == learned), None)
            if match is not None and match not in priority:
                priority.append(match)
        for row in pareto + rows:
            if row not in priority:
                priority.append(row)
        return [self._snapshot(r["canonical_layout_identifier"]) for r in priority[:max(4, self.lookahead)]]

    def _learned_variants(self, snapshot, step):
        parent = candidate_identity(snapshot)
        ledgers = {s["stage_id"]: s for s in self.bounds[parent]["stages"]}
        plans = sorted(stage_plans(snapshot), key=lambda p: (-ledgers.get(p["stage_id"], {}).get(
            "components", {}).get("key_qrom", 0), p["depth"]))
        nodes = {node.prefix: node for node in snapshot.nodes}
        for plan in plans:
            for target in reversed(range(plan["binary_probe_rounds"])):
                if self.stop_reason is not None or len(self.proposals) >= self.policy.max_proposals:
                    return
                blockers = [r for r in plan["frontier"] if r["correction_bound"] >= 1 << target]
                details = dict(parent_layout=parent, generation=step, stage=plan["stage_id"],
                    target_rounds=target, old_rounds=plan["binary_probe_rounds"],
                    blockers=[r["node_id"] for r in blockers], fitter=self.fitter_mode,
                    topology="fixed", target_is_guaranteed=False)
                overrides = {}
                alternatives = {}
                started = time.perf_counter()
                try:
                    for row in blockers:
                        node = nodes[tuple(row["node_prefix"])]
                        if self.fitter_mode == "bucket":
                            key = node.table, node.owned, target
                            if key not in self.bucket_fits:
                                fitted = fit_bucket(node.table, node.owned, self.records.key_width, target,
                                                    reserve=self.reserve_fits, account=self._fit_account)
                                self.bucket_fits[key] = fitted
                            models = self.bucket_fits[key]["candidates"]
                        else:
                            models = [self.best_model(node.table, node.owned)]
                        models = [model for model in models if min(node.m, model.e_high - model.e_low) < 1 << target]
                        if models:
                            alternatives[node.prefix] = models
                            overrides[node.prefix] = models[0]
                except _BudgetExhausted as error:
                    rejected = self._record("learned_bucket_cohort", details, "learned_optimization")
                    if rejected is not None:
                        rejected.update(status="REJECTED_FIT_LIMIT", reason=str(error))
                    return
                finally:
                    self.fit_seconds += time.perf_counter() - started
                details["fitted_blockers"] = len(overrides)
                details["all_blockers_targeted"] = len(overrides) == len(blockers)
                if not overrides:
                    rejected = self._record("learned_bucket_cohort", details, "learned_optimization")
                    if rejected is not None:
                        rejected.update(status="REJECTED_TARGET", reason="NO_FITTED_BLOCKER_CROSSES_TARGET_BUCKET")
                    continue
                for variant in range(min(3, max(map(len, alternatives.values())))):
                    overrides = {prefix: models[min(variant, len(models) - 1)] for prefix, models in alternatives.items()}
                    verified = time.perf_counter()
                    changed = with_models(snapshot, overrides, family=self.fitter_mode)
                    self.cohort_verification_seconds += time.perf_counter() - verified
                    self._submit(changed, "learned_bucket_cohort", dict(details, coefficient_alternative=variant), "learned_optimization")
                    yield None

    def run(self):
        self._submit(self.baseline, "separator_fallback", {}, "separator_construction")
        self._evaluate(self.pending[0])
        if not self.fixed_topology:
            def initial():
                for root, source, details in ProvableSearch._separator_seeds(self):
                    yield lambda root=root, source=source, details=details: self._build(root, source, details, "separator_construction")
            self._fill(iter(initial()), min(self.separator_budget, 3), max(1, self.policy.max_proposals // 2))
            while len(self.costed) < self.separator_budget and self.stop_reason is None:
                parents = self._beam()
                before = len(self.costed)
                def variants():
                    for parent in parents:
                        for root, source, details in self._separator_variants(parent):
                            yield lambda root=root, source=source, details=details, parent=parent: self._build(
                                root, source, dict(details, parent_layout=candidate_identity(parent)), "separator_construction")
                self._fill(iter(variants()), self.separator_budget, max(1, self.policy.max_proposals // 2))
                if len(self.costed) == before:
                    break
        self.separator_phase_evaluations = len(self.costed)
        for identity in self.pending:
            self._row(identity).update(status="CERTIFIED_NOT_FULLY_EVALUATED", reason="RESERVED_POST_PARENT_BUDGET")
        self.pending.clear()
        for step in range(self.policy.refinement_steps):
            if len(self.costed) >= self.policy.max_evaluations:
                break
            parents = self._beam()
            self.reserved_learned_evaluation = self.learned_allowed
            self.parent_generations.append(dict(generation=step, parents=[candidate_identity(p) for p in parents]))
            remaining_steps = self.policy.refinement_steps - step
            target = len(self.costed) + math.ceil((self.policy.max_evaluations - len(self.costed)) / remaining_steps)
            def actions():
                iterators = []
                for parent in parents:
                    def learned(parent=parent):
                        for _ in self._learned_variants(parent, step):
                            yield lambda: None
                    def exact(parent=parent):
                        if self.fixed_topology:
                            return
                        for root, source, details in self._separator_variants(parent):
                            yield lambda root=root, source=source, details=details: self._build(root, source,
                                dict(details, parent_layout=candidate_identity(parent), generation=step), "exact_refinement")
                    iterators.append(learned() if self.learned_allowed else exact())
                    if self.learned_allowed and not self.fixed_topology:
                        iterators.append(exact())
                yield from _round_robin(iterators)
            self._fill(iter(actions()), target)
            keep = set(self.pending) | {candidate_identity(parent) for parent in self._beam()}
            for identity in list(self.snapshots):
                if identity not in keep:
                    del self.snapshots[identity]
                    self.snapshot_evictions += 1
        for identity in self.pending:
            self._row(identity).update(status="CERTIFIED_NOT_FULLY_EVALUATED", reason="FINITE_TOTAL_EVALUATION_BUDGET")
        self.stop_reason = self.stop_reason or ("COMPLETE_CIRCUIT_EVALUATION_LIMIT" if len(self.costed) >=
            self.policy.max_evaluations else "FINITE_NEIGHBORHOODS_OR_FIT_LIMIT")
        self.flush()
        return self.report()

    def report(self):
        rows = [r for r in self.proposals if "prediction" in r]
        learned = [r for r in rows if r["learned_nodes"]]
        feasible = [r for r in learned if r.get("actual_feasibility") == "FEASIBLE"]
        best = lambda values, field: min(values, key=field, default=None)
        compact = lambda row: None if row is None else dict(identity=row["canonical_layout_identifier"],
            learned_nodes=row["learned_nodes"], prediction=row["prediction"]["objective"],
            actual_objective=row.get("actual_objective"), feasibility=row.get("actual_feasibility", "UNKNOWN"))
        return dict(format="qnai.certified_learned_search.v1", policy=self.policy.to_dict(),
            proposals=self.proposals, proposal_count=len(self.proposals), evaluation_count=len(self.costed),
            model_fit_evaluations=self.model_fits, resource_model=self.resource_model.report(),
            stage_registry=self.stage_archive, bound_validations=self.bound_validations,
            false_certifications=self.false_certifications, stop_reason=self.stop_reason,
            phase_evaluations=self.phase_counts, separator_budget=self.separator_budget,
            separator_phase_evaluations=getattr(self, "separator_phase_evaluations", len(self.costed)),
            parent_generations=self.parent_generations, fitter=self.fitter_mode,
            learned_allowed=self.learned_allowed, cap_aware=self.cap_aware,
            best_analyzed_learned=compact(best(learned, lambda r: r["prediction"]["objective"]["upper"] or math.inf)),
            best_feasible_evaluated_learned=compact(best(feasible, lambda r: r["actual_objective"])),
            fitting_seconds=self.fit_seconds, complete_evaluation_seconds=self.evaluation_seconds,
            elapsed_seconds=time.perf_counter() - self.started,
            inherited_resource_groups="Not used; complete compiled-stage cohorts replace inherited filtered neighborhoods",
            coefficient_constraint_trials=self.constraint_trials, coefficient_constraint_pairs=self.constraint_pairs,
            intentional_constant_policy="Disabled; bucket fitter requires varying true ranks and predictions",
            constant_model_rejections=self.constant_rejections,
            snapshot_evictions=self.snapshot_evictions, snapshot_replays=self.snapshot_replays,
            retained_snapshots=len(self.snapshots), audit_write_seconds=self.audit_write_seconds,
            active_beam_limit=max(4, self.lookahead), pending_lookahead_limit=self.lookahead,
            materialization_seconds=self.materialization_seconds, candidate_plan_seconds=self.candidate_plan_seconds,
            cohort_verification_seconds=self.cohort_verification_seconds,
            guarantee="Full evaluator selects feasible winner; no guarantee of learned benefit or global optimality")
