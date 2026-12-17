from dataclasses import replace
from pathlib import Path
import json
import time

from qnli_v3.adaptive import AdaptivePolicy, generate_layouts, refine_layouts
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import BuilderConfig, build_snapshot, layout_from_snapshot
from qnli_v3.planner import _write_json

from .counting import count_resources, counting_backend
from .layout_search import DiverseSearch, correction_summary, search_type
from .profile_cache import ProfileCache


def select_snapshot(records, *, fanout, leaf_capacity, precision, epsilon,
                    candidate_limit, model_fit_limit, refinement_steps,
                    max_qubits, max_native_gates, workload, checkpoint_dir=None,
                    progress=None, baseline_rows=None, search_policy="diverse",
                    cost_cache_dir=None, reuse_profile=None, proposal_limit=None,
                    bound_analysis_limit=None, lookahead=None, exploration_interval=4,
                    learned_allowed=True, fitter_mode="bucket", separator_budget=None,
                    fixed_topology=False, cap_aware=True, initial_snapshot=None):
    from .crossover import MEMORY, fingerprint, source_hashes, validate_classical, validate_widths

    if candidate_limit < 1 or model_fit_limit < 1 or refinement_steps < 0:
        raise ValueError("Adaptive work budgets must be positive, with nonnegative refinement steps")
    if search_policy not in ("diverse", "legacy", "provable", "certified-learned"):
        raise ValueError("Unknown adaptive search policy")
    if proposal_limit is not None and proposal_limit < 1:
        raise ValueError("proposal_limit must be positive")
    if not learned_allowed and search_policy not in ("provable", "certified-learned"):
        raise ValueError("learned_allowed=False requires a certified policy")
    if initial_snapshot is not None and search_policy != "certified-learned":
        raise ValueError("Initial frozen parents require certified-learned")
    config = BuilderConfig(fanouts=(fanout,), leaf_capacity=leaf_capacity,
                          precisions=(precision,), epsilon=epsilon, precision_policy="auto")
    revision = fingerprint(source_hashes())
    records_id = records.fingerprint
    context = fingerprint(dict(revision=revision, records=records_id, workload=workload,
        config=config.to_dict(), candidate_limit=candidate_limit, model_fit_limit=model_fit_limit,
        refinement_steps=refinement_steps, max_qubits=max_qubits, max_native_gates=max_native_gates,
        memory=MEMORY, search_policy=search_policy, proposal_limit=proposal_limit,
        bound_analysis_limit=bound_analysis_limit, lookahead=lookahead,
        exploration_interval=exploration_interval, learned_allowed=learned_allowed,
        fitter_mode=fitter_mode, separator_budget=separator_budget, fixed_topology=fixed_topology,
        cap_aware=cap_aware, initial_snapshot=None if initial_snapshot is None else initial_snapshot.snapshot_hash))
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    evaluated, cache = [], {}
    best, best_key, best_profiles = None, None, None
    baseline_profiles = {}
    certified = {}
    cost_cache = None if cost_cache_dir is None else ProfileCache(cost_cache_dir,
        hashes=source_hashes(), records_id=records_id, workload_id=workload["fingerprint"],
        memory=MEMORY, epsilon=epsilon)

    def notify(stage, **details):
        if progress is not None:
            progress(dict(stage=stage, completed_candidates=len(evaluated), candidate_limit=candidate_limit, **details))

    notify("building_separator")
    baseline = build_snapshot(records, config=config, learned=False)
    if initial_snapshot is not None:
        from qnli_v3.model import Snapshot
        baseline = Snapshot.from_dict(initial_snapshot.to_dict())
        if baseline.records != records or baseline.config.epsilon != epsilon:
            raise ValueError("Initial parent records or accuracy do not match")
    baseline_layout = layout_from_snapshot(baseline, name="separator_fallback")
    if baseline_rows:
        expected = dict(records_fingerprint=records_id, workload_fingerprint=workload["fingerprint"],
            snapshot_hash=baseline.snapshot_hash, source_revision_id=revision, memory_backend=MEMORY,
            application_epsilon=epsilon, key_width=records.key_width, payload_width=records.payload_width,
            n=records.n, fanout=fanout, architecture="separator", correctness_status="PASS")
        for operation in ("point", "range"):
            row = baseline_rows[operation]
            if any(row.get(key) != value for key, value in expected.items()) or row.get("operation") != operation or row.get("status") != "COUNTED_VALIDATED":
                raise ValueError("Refusing an unmatched separator cache")
            baseline_profiles[operation] = {key: row[key] for key in ("metrics", "query_metadata", "arithmetic", "layout")}
            baseline_profiles[operation]["cache_source"] = "matched_separator_result"

    def evaluate(layout, supplied_snapshot=None):
        nonlocal best, best_key, best_profiles
        if search_policy == "certified-learned":
            from .certified_search import candidate_identity
            identity = candidate_identity(supplied_snapshot)
        else:
            identity = fingerprint(layout.root.to_dict())
        if identity in cache:
            return cache[identity]
        if len(evaluated) >= candidate_limit:
            return dict(status="REJECTED", reason="GLOBAL_CANDIDATE_EVALUATION_BUDGET")
        notify("validating_candidate", layout=identity, source=layout.name)
        snapshot = supplied_snapshot if search_policy == "certified-learned" else baseline if layout.root == baseline_layout.root else (
            replace(supplied_snapshot, config=config, layout=layout) if supplied_snapshot is not None else
            build_snapshot(records, config=config, layout=layout))
        validation = validate_classical(snapshot, workload, compact=True)
        operations, profiles = {}, {}
        for name, build in (("point", build_point), ("range", build_range)):
            path = checkpoint_dir / identity / f"{name}.json" if checkpoint_dir is not None else None
            profile = baseline_profiles.get(name) if layout.root == baseline_layout.root else None
            if profile is None and path is not None and path.exists():
                saved = json.loads(path.read_text())
                checksum = saved.pop("checksum", None)
                if checksum != fingerprint(saved) or saved.get("context") != context or saved.get("layout") != identity or saved.get("operation") != name:
                    raise ValueError("Refusing an incompatible or corrupted candidate checkpoint")
                profile = saved["profile"]
                profile["cache_source"] = "candidate_checkpoint"
            if profile is None and cost_cache is not None:
                profile = cost_cache.load(snapshot, name)
            if profile is None and reuse_profile is not None:
                profile = reuse_profile(snapshot, layout, name)
            notify("reusing_" + name if profile is not None else "counting_" + name,
                   layout=identity, source=layout.name, tree_height=snapshot.height, node_count=len(snapshot.nodes))
            if profile is None:
                started = time.perf_counter()
                with counting_backend():
                    query = build(snapshot, **MEMORY)
                emission = time.perf_counter() - started
                widths = validate_widths(snapshot, query.metadata.get("rank", {}).get("stages", []))
                allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", epsilon)
                metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
                profile = dict(metrics=metrics, arithmetic=widths, query_metadata=query.metadata,
                    memory_events=getattr(query.emitter, "memory_events", []),
                    emission_seconds=emission,
                    qrom_emission_seconds=getattr(query.emitter, "qrom_emission_seconds", 0.0),
                    cache_source="candidate_evaluation")
                del query
            error = profile["query_metadata"].get("preparation", {}).get("logical_state_error_bound", 0) + profile["metrics"]["synthesis_operator_error_bound"]
            if error > epsilon:
                raise ValueError("Adaptive candidate exceeds the range-state error allowance")
            if cost_cache is not None:
                cost_cache.save(snapshot, name, profile)
            if path is not None:
                saved = dict(context=context, layout=identity, operation=name, profile=profile)
                saved["checksum"] = fingerprint(saved)
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_json(path, saved)
            metrics = profile["metrics"]
            operations[name] = {key: metrics[key] for key in ("native_gates", "peak_qubits", "component_native_gates")}
            if search_policy == "certified-learned":
                operations[name].update({key: metrics[key] for key in ("logical_gates", "t_count", "native_operations", "peak_live_qubits")})
            profiles[name] = profile
            notify("saved_" + name, layout=identity, source=layout.name,
                   native_gates=metrics["native_gates"], peak_qubits=metrics["peak_qubits"])
        gates = sum(row["native_gates"] for row in operations.values())
        qubits = max(row["peak_qubits"] for row in operations.values())
        feasible = qubits <= max_qubits and (not max_native_gates or all(row["native_gates"] <= max_native_gates for row in operations.values()))
        result = dict(status="FEASIBLE" if feasible else "REJECTED_RESOURCE_LIMIT",
                      objective_native_gates=gates, peak_qubits=qubits, objective_depth=0,
                      canonical_layout_identifier=identity, operations=operations,
                      tree_height=snapshot.height, node_count=len(snapshot.nodes),
                      learned_nodes=sum(node.model is not None for node in snapshot.nodes),
                      source=layout.name, correctness_status=validation["status"],
                      correction_bounds=correction_summary(snapshot))
        evaluated.append(result)
        cache[identity] = result
        key = gates, qubits, identity
        if feasible and (best_key is None or key < best_key):
            best, best_key, best_profiles = snapshot, key, profiles
        notify("candidate_complete", layout=identity, source=layout.name, objective_native_gates=gates)
        if checkpoint_dir is not None:
            _write_json(checkpoint_dir / "completed_candidates.json", dict(context=context, candidates=evaluated,
                selected_layout=None if best_key is None else best_key[-1]))
        return result

    def on_certified(layout, snapshot):
        if snapshot is not None:
            identity = fingerprint(layout.root.to_dict())
            certified[identity] = dict(height=snapshot.height, path_bits=snapshot.path_bits,
                node_count=len(snapshot.nodes), learned_nodes=sum(node.model is not None for node in snapshot.nodes),
                maximum_window=max((node.max_window for node in snapshot.nodes if node.model is not None), default=0))
        evaluate(layout, snapshot)

    if search_policy not in ("provable", "certified-learned"):
        evaluate(baseline_layout)
    seed_limit = max(1, candidate_limit // (refinement_steps + 1))
    policy = AdaptivePolicy(fanout_choices=(fanout,), precision_choices=(precision,),
                            leaf_capacity=leaf_capacity, fallback_fanout=fanout,
                            fallback_leaf_capacity=leaf_capacity, max_layouts=seed_limit,
                            max_proposals=max(candidate_limit, 4 * candidate_limit),
                            max_evaluations=candidate_limit, max_model_fits=model_fit_limit,
                            refinement_steps=refinement_steps)
    notify("generating_layouts")
    if search_policy == "legacy":
        generated = generate_layouts(records, policy, on_certified=on_certified)
        notify("refining_layouts")
        refined = refine_layouts(records, generated.layouts, evaluate, replace(policy, max_layouts=policy.max_proposals),
                                on_certified=on_certified, certified_layouts=certified)
        proposals = []
        for phase, result in (("generation", generated), ("refinement", refined)):
            for row in result.report["proposals"]:
                compact = dict({key: value for key, value in row.items() if key != "layout"}, phase=phase)
                pending = [(row["layout"]["root"], 0)]
                nodes = []
                while pending:
                    node, depth = pending.pop()
                    nodes.append((node, depth))
                    pending.extend((child, depth + 1) for child in node["children"])
                compact.update(tree_height=max(depth for _, depth in nodes), node_count=len(nodes),
                    requested_learned_nodes=sum(node["learned"] is True for node, _ in nodes))
                compact.setdefault("learned_nodes", compact["requested_learned_nodes"])
                cost = cache.get(row["structure_id"])
                compact.update(evaluation_status="NOT_EVALUATED" if cost is None else "COMPLETE_CIRCUIT_COSTED",
                    correction_bounds=None if cost is None else cost["correction_bounds"],
                    operations=None if cost is None else cost["operations"])
                if "REJECTED" in row["status"] or "OMITTED" in row["status"] or row["status"] == "DUPLICATE":
                    compact.setdefault("reason", row["status"])
                proposals.append(compact)
        search_report = dict(format="qnai.legacy_search.v1",
            generation={key: value for key, value in generated.report.items() if key != "proposals"},
            refinement={key: value for key, value in refined.report.items() if key != "proposals"},
            proposals=proposals)
        generation_stop = generated.report["stop_reason"]
        refinement_stop = refined.report["stop_reason"]
    else:
        diverse_policy = replace(policy, max_layouts=candidate_limit,
                                 max_proposals=max(8 * candidate_limit, 16)
                                 if proposal_limit is None else proposal_limit)
        baseline = replace(baseline, layout=baseline_layout)
        def save_search(value):
            if checkpoint_dir is not None:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                _write_json(checkpoint_dir / "candidate_audit.json", value)
        if search_policy == "certified-learned":
            search = search_type(search_policy)(records, config, diverse_policy, baseline, evaluate,
                save=save_search, max_qubits=max_qubits, max_native_gates=max_native_gates,
                bound_analysis_limit=bound_analysis_limit, lookahead=lookahead, learned_allowed=learned_allowed,
                separator_budget=separator_budget, fixed_topology=fixed_topology, fitter_mode=fitter_mode,
                cap_aware=cap_aware)
        elif search_policy == "provable":
            search = search_type(search_policy)(records, config, diverse_policy, baseline, evaluate,
                save=save_search, max_qubits=max_qubits, max_native_gates=max_native_gates,
                bound_analysis_limit=bound_analysis_limit, lookahead=lookahead,
                exploration_interval=exploration_interval, learned_allowed=learned_allowed)
        else:
            search = DiverseSearch(records, config, diverse_policy, baseline, evaluate, save=save_search)
        search_report = search.run()
        generation_stop = refinement_stop = search_report["stop_reason"]
    if best is None:
        raise ValueError("No certified adaptive candidate satisfies the resource limits")
    report = dict(format="qnai.adaptive_selection.v2", candidates=evaluated,
                  search_policy=search_policy, search=search_report,
                  selected_layout=best_key[-1], selected_height=best.height,
                  baseline_height=baseline.height,
                  selected_is_separator=all(node.model is None for node in best.nodes),
                  objective="One point query plus one range query, including cleanup; peak qubits break gate ties",
                  scope="Bounded heuristic search, not a global optimum. Circuit depth is not a selection metric.",
                  generation_stop_reason=generation_stop,
                  refinement_stop_reason=refinement_stop,
                  seed_layout_budget=seed_limit if search_policy == "legacy" else min(candidate_limit, 7),
                  refinement_evaluation_reserve=candidate_limit - (seed_limit if search_policy == "legacy" else min(candidate_limit, 7)),
                  circuit_cache_hits=0 if cost_cache is None else cost_cache.hits,
                  circuit_cache_misses=0 if cost_cache is None else cost_cache.misses,
                  policy=(policy if search_policy == "legacy" else diverse_policy).to_dict(),
                  selected_profiles=best_profiles)
    notify("selection_complete", layout=best_key[-1], tree_height=best.height)
    return best, report
