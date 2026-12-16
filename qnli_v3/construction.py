from .model import BuilderConfig, build_snapshot
from .planner import CandidateSpec


def _learned_layout(layout):
    def visit(node):
        return node.learned is not False or any(visit(child) for child in node.children)
    return visit(layout.root)


def propose_candidates(records, *, fanouts=(4,), leaf_capacities=(16,), precisions=(8, 32),
                       window_budgets=(None,), tile_sizes=(), auto_tiles=True,
                       max_qubits=1024, max_tile_candidates=4, adaptive=True,
                       max_layouts=8, max_proposals=128, refinement_steps=1,
                       corrections=("binary", "count"), traversals=("path",),
                       lookups=("direct",), swap_sizes=(1,), preparations=("compact",),
                       compressions=("raw", "prefix", "delta"), max_depth=None,
                       max_model_fits=100000, precision_policy="auto"):
    from .adaptive import AdaptivePolicy, generate_layouts
    from .memory import tile_candidates

    profiles = list(dict.fromkeys((value,) for value in precisions))
    combined = tuple(dict.fromkeys(precisions))
    if len(combined) > 1:
        profiles.append(combined)
    layouts, reports = [], []
    if adaptive:
        for capacity in leaf_capacities:
            for window in window_budgets:
                policy = AdaptivePolicy(fanout_choices=tuple(fanouts), precision_choices=tuple(precisions),
                                        leaf_capacity=capacity, fallback_fanout=fanouts[0],
                                        fallback_leaf_capacity=capacity, max_window=window,
                                        max_depth=max_depth, max_layouts=max_layouts,
                                        max_proposals=max_proposals, refinement_steps=refinement_steps,
                                        max_model_fits=max_model_fits, precision_policy=precision_policy)
                generated = generate_layouts(records, policy)
                reports.append(generated.report)
                for layout in generated:
                    layouts.append((tuple(fanouts), capacity, tuple(precisions), _learned_layout(layout), window, layout))
    else:
        for capacity in leaf_capacities:
            for fanout in fanouts:
                for window in window_budgets:
                    for learned in (False, True):
                        for profile in profiles if learned else profiles[:1]:
                            layouts.append(((fanout,), capacity, profile, learned, window, None))
    if not any(not row[3] for row in layouts):
        layouts.insert(0, ((fanouts[0],), leaf_capacities[0], profiles[0], False, None, None))
    specs, seen, core_reports = [], set(), []
    for fanout, capacity, precision, learned, window, layout in layouts:
        config = BuilderConfig(fanouts=fanout, leaf_capacity=capacity, precisions=precision,
                               max_window=window, max_depth=max_depth, precision_policy=precision_policy)
        try:
            snapshot = build_snapshot(records, config=config, learned=learned, layout=layout)
        except ValueError as error:
            core_reports.append({"layout": None if layout is None else layout.to_dict(), "status": "REJECTED_BEFORE_EMISSION", "reason": str(error)})
            continue
        cores = list(tile_sizes)
        if auto_tiles:
            cores.extend(tile_candidates(snapshot, max_qubits=max_qubits, max_candidates=max_tile_candidates))
        cores = list(dict.fromkeys(cores))
        core_reports.append({"snapshot_hash": snapshot.snapshot_hash, "proposed_tile_cores": cores,
                             "generation": "DATA_ROW_COUNTS_COMPRESSION_BOUNDARIES_AND_QUBIT_CAP" if auto_tiles else "CALLER"})
        for traversal in traversals:
            for preparation in preparations:
                for lookup in lookups:
                    for swap_size in swap_sizes if lookup == "select_swap" else (1,):
                        memory = [("direct", 1, "raw", correction) for correction in corrections]
                        memory.extend(("tile", core, compression, correction)
                                      for core in cores for compression in compressions for correction in corrections)
                        for access, core, compression, correction in memory:
                            spec = CandidateSpec(fanout, capacity, precision, learned, access, core,
                                                 compression, window,
                                                 None if layout is None else layout.to_dict(),
                                                 correction, traversal, lookup, swap_size, preparation,
                                                 max_depth=max_depth, precision_policy=precision_policy)
                            if spec.identifier not in seen:
                                specs.append(spec)
                                seen.add(spec.identifier)
    report = {"policy": "ADAPTIVE_CONTIGUOUS_REGIONS" if adaptive else "BALANCED_PROFILE_GRID",
              "precision_policy": precision_policy,
              "adaptive_reports": reports, "tile_proposals": core_reports,
              "complete_proposed_specs": len(specs),
              "axes": dict(fanouts=list(fanouts), leaf_capacities=list(leaf_capacities),
                           precisions=list(precisions), windows=list(window_budgets),
                           traversals=list(traversals), corrections=list(corrections),
                           lookups=list(lookups), preparations=list(preparations)),
              "global_optimality_claim": False}
    return specs, report
