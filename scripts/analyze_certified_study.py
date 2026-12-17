import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform

from qnai.certified_study import PRIMARY, completed_case, summarize
from qnai.crossover import source_hashes
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import _read_checked, _save_checked
from scripts.analyze_provable_study import compact_rows, compressed_rows, restore_rows


def topology(node):
    return (node["start"], node["end"], tuple(node["owned"]), tuple(node["prefix"]),
            tuple(topology(child) for child in node["children"]))


def check_prediction(prediction, operations):
    if prediction["objective"]["upper"] is None:
        return False
    if set(prediction["operations"]) != set(operations):
        raise AssertionError("Incomplete operation set in finite certificate")
    for name, bounds in prediction["operations"].items():
        actual = operations[name]
        for field in ("native_gates", "logical_gates", "t_count", "peak_qubits", "peak_live_qubits"):
            if field not in bounds:
                continue
            if actual[field] < bounds[field]["lower"] or (bounds[field]["upper"] is not None and actual[field] > bounds[field]["upper"]):
                raise AssertionError("False pre-evaluation interval: " + name + ":" + field)
        if Counter(actual["native_operations"]) != Counter(bounds["native_operations"]):
            raise AssertionError("False native operation histogram")
    objective = sum(value["native_gates"] for value in operations.values())
    if not prediction["objective"]["lower"] <= objective <= prediction["objective"]["upper"]:
        raise AssertionError("False combined objective interval")
    return True


def export(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    manifest, runtime = _read_checked(study / "manifest.json"), _read_checked(study / "runtime.json")
    if runtime["status"] not in ("COMPLETE", "COMPLETE_WITH_INCOMPLETE_CASES", "TIME_BUDGET_EXHAUSTED"):
        raise ValueError("Export requires a completed or explicitly deadlined study")
    if manifest["identity"]["source_hashes"] != source_hashes() or manifest["identity"]["runtime"] != circuit_runtime():
        raise ValueError("Export requires the frozen experimental sources/runtime")
    if (output / "provenance.json").exists() and _read_checked(output / "provenance.json")["study_manifest"] != manifest:
        raise ValueError("Output belongs to a different frozen study")
    output.mkdir(parents=True, exist_ok=True)
    reports = [(p, report) for p in sorted((study / "cases").glob("*/*/*/*/*/result.json"))
               if (report := completed_case(p)) is not None]
    groups, artifacts, candidates, cases, operations, registry = {}, {}, [], [], [], {}
    statistics = dict(analyzed=0, checked=0, not_fully_evaluated=0, false_bounds=0,
                      positive_parent_certificates=0, positive_checked=0, qubit_intervals_checked=0,
                      unknown_predictions=0)
    scope_stats = {}
    for path, report in reports:
        if report["source_hashes"] != manifest["identity"]["source_hashes"] or report["runtime"] != manifest["identity"]["runtime"]:
            raise ValueError("Mixed source/runtime case evidence")
        key = (report["dataset"], report["records"], report["fanout"], report["cap_mode"], report["repetition"], report["evidence_scope"])
        groups.setdefault(key, {})[report["arm"]] = (path, report)
        artifacts[str(path.relative_to(study))] = hashlib.sha256(path.read_bytes()).hexdigest()
        context = dict(dataset=report["dataset"], records=report["records"], fanout=report["fanout"],
            cap_mode=report["cap_mode"], repetition=report["repetition"], evidence_scope=report["evidence_scope"], arm=report["arm"])
        search = report["selection"]["search"]
        local = dict.fromkeys(statistics, 0)
        local["false_bounds"] = search.get("false_certifications", 0)
        if local["false_bounds"]:
            raise AssertionError("Study reports an unsound bound")
        lookup = {r["canonical_layout_identifier"]: r for r in report["selection"]["candidates"]}
        for stage in search.get("stage_registry", {}).values():
            identity = search["resource_model"]["context_id"], stage["stage_id"]
            projection = dict(stage["plan"]["compiled_identity"])
            if identity in registry and registry[identity]["ledger"]["plan"]["compiled_identity"] != projection:
                raise AssertionError("Conflicting compiled stage identities")
            registry[identity] = dict(context_id=identity[0], stage_id=identity[1], ledger=stage)
        for proposal in search["proposals"]:
            row = dict(case=context, proposal=proposal)
            candidates.append(row)
            actual = {}
            if proposal.get("evaluation_status") == "COMPLETE_CIRCUIT_COSTED":
                for name in ("point", "range"):
                    checkpoint = path.parent / "checkpoints" / proposal["canonical_layout_identifier"] / (name + ".json")
                    saved = _read_checked(checkpoint)
                    if saved["layout"] != proposal["canonical_layout_identifier"] or saved["operation"] != name:
                        raise ValueError("Checkpoint candidate identity mismatch")
                    metrics = saved["profile"]["metrics"]
                    actual[name] = {field: metrics[field] for field in ("native_gates", "logical_gates", "t_count",
                        "peak_qubits", "peak_live_qubits", "native_operations")}
                    artifacts[str(checkpoint.relative_to(study))] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                row["actual_operations"] = actual
            if "prediction" not in proposal:
                continue
            local["analyzed"] += 1
            prediction = proposal["prediction"]
            local["unknown_predictions"] += int(prediction["objective"]["upper"] is None)
            positive = proposal["resource_certificate"]["status"] == "PROVEN_GATE_IMPROVEMENT"
            local["positive_parent_certificates"] += int(positive)
            if not actual:
                local["not_fully_evaluated"] += 1
                continue
            checked = check_prediction(prediction, actual)
            local["checked"] += int(checked)
            local["qubit_intervals_checked"] += int(checked and all(
                value["peak_qubits"]["upper"] is not None for value in prediction["operations"].values()))
            parent = lookup.get(proposal["resource_certificate"]["reference_id"])
            if positive and parent is not None:
                objective = sum(m["native_gates"] for m in actual.values())
                saving = parent["objective_native_gates"] - objective
                if saving <= 0 or saving < proposal["resource_certificate"]["savings"]["lower"]:
                    raise AssertionError("False strict parent-relative saving")
                local["positive_checked"] += 1
        if local["checked"] != search.get("bound_validations", 0):
            raise AssertionError("Checked bound count differs from worker evidence")
        for field in statistics:
            statistics[field] += local[field]
        scoped = scope_stats.setdefault(report["evidence_scope"], dict.fromkeys(statistics, 0))
        for field in scoped:
            scoped[field] += local[field]
        counts = Counter((p.get("family", p["source"]), p["phase"], p["status"],
                          "learned" if p.get("learned_nodes") else "no_model_or_unknown") for p in search["proposals"])
        cases.append(dict(case=context, records_fingerprint=report["records_fingerprint"],
            workload_fingerprint=report["workload_fingerprint"], source=report["source"], epsilon=report["epsilon"],
            key_width=report["key_width"], payload_width=report["payload_width"],
            selected_layout=report["selected_layout"], snapshot_bytes=report["snapshot_serialized_bytes"],
            catalog_union_bytes=report["classical_catalog_union_bytes"],
            parent_construction=report["parent_construction"], resource_model=search.get("resource_model"),
            best_analyzed_learned=search.get("best_analyzed_learned"),
            best_feasible_evaluated_learned=search.get("best_feasible_evaluated_learned"),
            phase_evaluations=search.get("phase_evaluations"), full_evaluations=report["effective_evaluations"],
            proposals=search.get("proposal_count"), fit_units=search.get("model_fit_evaluations"),
            phase_generation_counts=[dict(family=k[0], phase=k[1], status=k[2], placement=k[3], count=v)
                                     for k, v in sorted(counts.items())],
            worker_peak_rss_bytes=report["worker_peak_rss_bytes"],
            persisted_bytes=report["persisted_bytes_before_result"], selection_seconds=report["selection_seconds"],
            profiling={key: value for key, value in search.items() if key.endswith("_seconds")},
            parent_generations=search.get("parent_generations"), selected_stage_ledgers=report["selected_stage_ledgers"]))
        for name, metrics in report["operations"].items():
            if sum(metrics["disjoint_component_native_gates"].values()) != metrics["native_gates"]:
                raise AssertionError("Selected component ledger is not disjoint and complete")
            if metrics["range_state_error_bound"] > report["epsilon"]:
                raise AssertionError("Range error contract changed")
            operations.append(dict(case=context, operation=name, metrics=metrics))
    comparisons = []
    for key, arms in sorted(groups.items()):
        if key[5] == "cold_timing_replica":
            expected = ("adaptive-exact", "certified-learned")
        elif key[3] == "strict":
            expected = ("adaptive-exact", "insertion", "exact-post-parent", "certified-learned")
        else:
            expected = PRIMARY
        complete = all(name in arms for name in expected)
        eligible = [name for name, (path, report) in arms.items()]
        pareto = [name for name in eligible if not any(
            arms[other][1]["objective_native_gates"] <= arms[name][1]["objective_native_gates"] and
            arms[other][1]["peak_qubits"] <= arms[name][1]["peak_qubits"] and
            (arms[other][1]["objective_native_gates"] < arms[name][1]["objective_native_gates"] or
             arms[other][1]["peak_qubits"] < arms[name][1]["peak_qubits"]) for other in eligible if other != name)]
        primary = [arms[name][1] for name in ("diverse", "provable", "adaptive-exact", "certified-learned") if name in arms]
        equal_completed = len(primary) == 4 and len({r["effective_evaluations"] for r in primary}) == 1
        insertion_check = None
        if "insertion" in arms and "adaptive-exact" in arms:
            parent_path, parent = arms["adaptive-exact"]
            child_path, child = arms["insertion"]
            original = json.loads((parent_path.parent / "selected_snapshot.json").read_text())
            learned = json.loads((child_path.parent / "selected_snapshot.json").read_text())
            if topology(original["root"]) != topology(learned["root"]) or original["path_widths"] != learned["path_widths"]:
                raise AssertionError("Fixed-topology intervention changed topology")
            insertion_check = dict(topology_preserved=True,
                gate_ratio_same_exact_topology=child["objective_native_gates"] / parent["objective_native_gates"],
                qubit_ratio_same_exact_topology=child["peak_qubits"] / parent["peak_qubits"],
                learned_nodes=child["learned_nodes"], parent_evaluations=parent["effective_evaluations"],
                post_parent_evaluations=child["effective_evaluations"],
                total_constructed_path_seconds=parent["selection_seconds"] + child["selection_seconds"])
        per_operation = {}
        for name, (_, report) in arms.items():
            per_operation[name] = {}
            for reference in ("separator", "diverse", "provable", "adaptive-exact"):
                if reference not in arms:
                    continue
                per_operation[name][reference] = {operation: dict(
                    gate_ratio=metrics["native_gates"] / arms[reference][1]["operations"][operation]["native_gates"],
                    qubit_ratio=metrics["peak_qubits"] / arms[reference][1]["operations"][operation]["peak_qubits"])
                    for operation, metrics in report["operations"].items()}
        comparisons.append(dict(dataset=key[0], records=key[1], fanout=key[2], cap_mode=key[3], repetition=key[4],
            evidence_scope=key[5], complete=complete, missing=[name for name in expected if name not in arms],
            equal_actual_primary_evaluation_counts=equal_completed, pareto_selected_arms=pareto,
            insertion_control=insertion_check, per_operation_ratios=per_operation,
            selected={name: dict(gates=r["objective_native_gates"], peak_qubits=r["peak_qubits"],
                learned_nodes=r["learned_nodes"], selection_seconds=r["selection_seconds"],
                rss_bytes=r["worker_peak_rss_bytes"], evaluations=r["effective_evaluations"],
                cold=r["independent_cold_cache"], qubit_cap=r["qubit_cap"])
                for name, (_, r) in arms.items()}))
    rows = summarize(study)
    if rows:
        with (output / "ratios.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()} for row in rows)
    identifiers = {}
    for name, values in (("candidate_audit", candidates), ("stage_ledgers", [registry[k] for k in sorted(registry)]),
                         ("case_details", cases), ("operation_metrics", operations)):
        encoded = compact_rows(values, identifiers)
        if restore_rows(encoded, list(identifiers)) != values:
            raise AssertionError("Lossy evidence compression")
        compressed_rows(output / (name + ".jsonl.gz"), encoded)
    compressed_rows(output / "identifiers.jsonl.gz", [dict(identifiers=list(identifiers))])
    _save_checked(output / "comparisons.json", dict(groups=comparisons))
    _save_checked(output / "certificate_summary.json", dict(totals=statistics, by_scope=scope_stats,
        interpretation="Only checked predictions have empirical full-count validation. Unsupported/unevaluated bounds are not relabeled."))
    provenance = dict(study_manifest=manifest, runtime=runtime, platform=platform.platform(), machine=platform.machine(),
        exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), original_artifacts_sha256=artifacts,
        evidence_encoding="Lossless {$id:index} references into identifiers.jsonl.gz; use restore_rows",
        raw_datasets_included=False, expanded_circuits_included=False,
        incomplete_groups=[group for group in comparisons if not group["complete"]])
    provenance["evidence_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())
                                     if p.is_file() and p.name != "provenance.json"}
    _save_checked(output / "provenance.json", provenance)
    print(json.dumps(statistics, sort_keys=True))
    return statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.study, args.output)


if __name__ == "__main__":
    main()
