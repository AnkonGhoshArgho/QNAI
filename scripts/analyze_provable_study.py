import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from qnai.crossover import fingerprint, source_hashes
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import ARMS, _read_checked, _save_checked, summarize
from qnli_v3.resources import _ccx_template


def compressed_rows(path, rows):
    with path.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            for row in rows:
                compressed.write((json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode())


def compact_rows(rows, identifiers):
    def encode(value):
        if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value):
            if value not in identifiers:
                identifiers[value] = len(identifiers)
            return {"$id": identifiers[value]}
        if isinstance(value, dict):
            if set(value) == {"$id"}:
                raise ValueError("Reserved evidence reference in original artifact")
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value
    return [encode(row) for row in rows]


def restore_rows(rows, identifiers):
    def decode(value):
        if isinstance(value, dict):
            if set(value) == {"$id"}:
                return identifiers[value["$id"]]
            return {key: decode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item) for item in value]
        return value
    return [decode(row) for row in rows]


def export(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    manifest = _read_checked(study / "manifest.json")
    runtime = _read_checked(study / "runtime.json")
    if runtime["status"] != "COMPLETE":
        raise ValueError("Only a terminal completed study can be exported")
    if (output / "provenance.json").exists():
        previous = _read_checked(output / "provenance.json")
        if previous["study_manifest"] != manifest:
            raise ValueError("Output already belongs to a different frozen study")
    if manifest["identity"]["runtime"] != circuit_runtime():
        raise ValueError("Export runtime differs from frozen native compiler")
    if manifest["identity"]["source_hashes"] != source_hashes():
        raise ValueError("Export requires the frozen experimental source revision")
    output.mkdir(parents=True, exist_ok=True)
    raw_rows = summarize(study)
    reports, hashes, checkpoint_hashes = [], {}, {}
    for path in sorted((study / "cases").glob("*/*/*/result.json")):
        report = _read_checked(path)
        if report["source_hashes"] != manifest["identity"]["source_hashes"]:
            raise ValueError("Mixed code revisions in study")
        reports.append((path, report))
        hashes[str(path.relative_to(study))] = hashlib.sha256(path.read_bytes()).hexdigest()
    grouped = {}
    for path, report in reports:
        key = report["dataset"], report["records"], report["fanout"], report["evidence_scope"]
        grouped.setdefault(key, {})[report["arm"]] = report
    rows = []
    for row in raw_rows:
        arms = grouped[row["dataset"], row["records"], row["fanout"], row["evidence_scope"]]
        a, b = arms.get("diverse"), arms.get("provable")
        full_primary = (a is not None and b is not None and
                        a["effective_evaluations"] == b["effective_evaluations"] == row["candidate_budget"])
        rows.append(dict(row, primary_equal_complete_budget=full_primary,
            adaptive_separator_equal_complete_budget="adaptive-separator" in arms and
                arms["adaptive-separator"]["effective_evaluations"] == row["candidate_budget"]))
    if rows:
        with (output / "ratios.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    candidate_rows, registry, operations, possible_examples = [], {}, [], []
    record_contexts = {report["records_fingerprint"]: report["selection"]["search"]["resource_model"]["context_id"]
        for path, report in reports if "resource_model" in report["selection"]["search"]}
    totals = dict(checked_predictions=0, false_certifications=0, bounded_candidates=0,
                  analyzed_candidates=0, fully_evaluated_candidates=0,
                  certified_parent_improvements=0, certified_parent_improvements_checked=0,
                  not_fully_evaluated_predictions=0, unsupported=0, undecided=0,
                  incomplete_groups=0, unequal_primary_evaluation_groups=0)
    case_records = []
    for path, report in reports:
        selection = report["selection"]
        context = dict(dataset=report["dataset"], records=report["records"], fanout=report["fanout"],
            arm=report["arm"], evidence_scope=report["evidence_scope"])
        search = selection["search"]
        totals["fully_evaluated_candidates"] += len(selection["candidates"])
        for stage_id, ledger in search.get("stage_registry", {}).items():
            if ledger["plan"].get("format") != "qnai.compiled_stage_plan.v2":
                raise ValueError("Legacy stage identity requires fresh revalidation, not relabeling")
            identity = search["resource_model"]["context_id"], stage_id
            if identity in registry and registry[identity]["ledger"] != ledger:
                raise AssertionError("A frozen fragment identity has conflicting costs")
            registry[identity] = dict(context_id=identity[0], stage_id=stage_id, ledger=ledger)
        for ledger in report["selected_stage_ledgers"]:
            identity = record_contexts[report["records_fingerprint"]], ledger["stage_id"]
            if identity in registry and registry[identity]["ledger"] != ledger:
                raise AssertionError("Selected-stage audit conflicts with a pre-evaluation fragment")
            registry[identity] = dict(context_id=identity[0], stage_id=identity[1], ledger=ledger)
        proposals = search["proposals"]
        lookup = {row["canonical_layout_identifier"]: row for row in proposals
                  if row.get("evaluation_status") == "COMPLETE_CIRCUIT_COSTED" and
                  row.get("canonical_layout_identifier")}
        for row in proposals:
            exported = dict(case=context, proposal=row)
            candidate_rows.append(exported)
            if row.get("evaluation_status") == "COMPLETE_CIRCUIT_COSTED":
                actual_metrics = {}
                for name in ("point", "range"):
                    checkpoint = path.parent / "checkpoints" / row["canonical_layout_identifier"] / (name + ".json")
                    saved = _read_checked(checkpoint)
                    if saved["layout"] != row["canonical_layout_identifier"] or saved["operation"] != name:
                        raise AssertionError("Candidate checkpoint identity differs from proposal")
                    actual_metrics[name] = {key: saved["profile"]["metrics"][key] for key in
                        ("native_gates", "logical_gates", "t_count", "peak_qubits", "native_operations")}
                    checkpoint_hashes[str(checkpoint.relative_to(study))] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                if sum(value["native_gates"] for value in actual_metrics.values()) != row["objective_native_gates"]:
                    raise AssertionError("Full checkpoint cost differs from candidate result")
                exported["full_operation_metrics"] = actual_metrics
            if "prediction" not in row:
                continue
            totals["analyzed_candidates"] += 1
            prediction = row["prediction"]
            bounded = prediction["objective"]["upper"] is not None
            totals["bounded_candidates"] += int(bounded)
            status = row["resource_certificate"]["status"]
            totals["unsupported"] += int(status == "UNSUPPORTED")
            totals["undecided"] += int(status == "UNDECIDED")
            positive = status == "PROVEN_GATE_IMPROVEMENT"
            totals["certified_parent_improvements"] += int(positive)
            evaluated = row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"
            if not evaluated:
                totals["not_fully_evaluated_predictions"] += 1
                continue
            if bounded:
                for name, bound in prediction["operations"].items():
                    for field in ("native_gates", "logical_gates", "t_count"):
                        value = actual_metrics[name][field]
                        if not bound[field]["lower"] <= value <= bound[field]["upper"]:
                            raise AssertionError("False pre-evaluation resource certificate: " + field)
                    if Counter(bound["native_operations"]) != Counter(actual_metrics[name]["native_operations"]):
                        raise AssertionError("False pre-evaluation native operation histogram")
                    if actual_metrics[name]["peak_qubits"] < bound["peak_qubits"]["lower"]:
                        raise AssertionError("False public-qubit lower bound")
                totals["checked_predictions"] += 1
            parent_id = row["resource_certificate"]["reference_id"]
            parent = lookup.get(parent_id)
            if positive and parent is not None:
                saving = parent["objective_native_gates"] - row["objective_native_gates"]
                lower = row["resource_certificate"]["savings"]["lower"]
                if saving < lower or saving <= 0:
                    raise AssertionError("False strict-saving certificate")
                totals["certified_parent_improvements_checked"] += 1
                if report["evidence_scope"] == "real_nested_pilot":
                    possible_examples.append((path, report, row, parent))
        totals["false_certifications"] += search.get("false_certifications", 0)
        case_records.append(dict(context, records_fingerprint=report["records_fingerprint"],
            workload_fingerprint=report["workload_fingerprint"], source=report["source"],
            key_width=report["key_width"], payload_width=report["payload_width"],
            sample_seed=report["sample_seed"], query_seed=report["query_seed"], epsilon=report["epsilon"],
            selected_layout=report["selected_layout"], construction_trajectory=report["construction_trajectory"],
            selected_stage_ids=[stage["stage_id"] for stage in report["selected_stage_ledgers"]],
            selected_stage_context_id=record_contexts[report["records_fingerprint"]],
            selected_stage_scope=report["post_selection_prediction_scope"],
            fixed_topology_model_removal=report["fixed_topology_model_removal"],
            resource_model=search.get("resource_model"),
            certificate_status_counts=search.get("certificate_status_counts"),
            snapshot_serialized_bytes=report["snapshot_serialized_bytes"],
            classical_catalog_union_bytes=report["classical_catalog_union_bytes"],
            worker_seconds=report["worker_seconds"]))
        for operation, metrics in report["operations"].items():
            operations.append(dict(**context, operation=operation, native_gates=metrics["native_gates"],
                logical_gates=metrics["logical_gates"], t_count=metrics["t_count"],
                peak_qubits=metrics["peak_qubits"], circuit_depth=metrics["circuit_depth"],
                t_depth=metrics["t_depth"], range_state_error_bound=metrics["range_state_error_bound"],
                components=metrics["disjoint_component_native_gates"],
                adjoint_replay_native_gates_diagnostic=metrics["adjoint_replay_native_gates"]))
    for key, arms in grouped.items():
        if key[3] != "real_nested_pilot":
            continue
        totals["incomplete_groups"] += int(not all(arm in arms for arm in ARMS))
        totals["unequal_primary_evaluation_groups"] += int(not all(arm in arms for arm in ("diverse", "provable"))
            or len({arms[arm]["effective_evaluations"] for arm in ("diverse", "provable") if arm in arms}) != 1
            or any(arms[arm]["effective_evaluations"] != arms[arm]["candidate_budget"]
                   for arm in ("diverse", "provable") if arm in arms))
    if possible_examples:
        def example_key(item):
            path, report, row, parent = item
            baseline = report["selection"]["candidates"][0]["objective_native_gates"]
            return (not row["source"].startswith("refine_provable"), row["objective_native_gates"] >= baseline,
                    -row["resource_certificate"]["savings"]["lower"])
        path, report, child, parent = min(possible_examples, key=example_key)
        registry_case = report["selection"]["search"]["stage_registry"]
        selected_stages = lambda row: [registry_case[i] for i in row["prediction"]["stage_ids"]]
        old_stages, new_stages = selected_stages(parent), selected_stages(child)
        old_sum = sum(x["native_gates"] for x in old_stages)
        new_sum = sum(x["native_gates"] for x in new_stages)
        shell = sum(x["nonstage_native_gates"] for x in child["prediction"]["operations"].values())
        if shell + 6 * new_sum != child["actual_objective"] or shell + 6 * old_sum != parent["actual_objective"]:
            raise AssertionError("Worked decomposition does not reconcile")
        point = json.loads((path.parent / "checkpoints" / child["canonical_layout_identifier"] / "point.json").read_text())
        event = next((x for x in point["profile"]["memory_events"] if x["category"] == "keys"
                      and not x["inverse"] and x["address_bits"] > 1), None)
        qrom_example = None
        if event is not None:
            tau = sum(_ccx_template().count_ops().values())
            zeros, roots = event["selector_x"] // 4, event["selector_cx"] // 2
            edges = event["selector_ccx"] // 2 + roots
            value = event["one_bits"] + 4 * zeros + 2 * roots + 2 * (edges - roots) * tau
            qrom_example = dict(one_bits=event["one_bits"], zeros=zeros, roots=roots, edges=edges,
                tau_ccx=tau, native_gates=value, direct_logical_operations=event["qrom_operations"])
        def stage_summary(stage):
            return {key: value for key, value in stage.items() if key != "plan"} | dict(
                plan={key: value for key, value in stage["plan"].items()
                      if key not in ("frontier", "required_actions", "blockers")},
                frontier_members=len(stage["plan"]["frontier"]),
                default_target_blocker_count=len(stage["plan"]["blockers"]))
        example = dict(dataset=report["dataset"], records=report["records"], fanout=report["fanout"],
            arm=report["arm"], source=child["source"], action=child["details"],
            parent_layout=parent["canonical_layout_identifier"], candidate_layout=child["canonical_layout_identifier"],
            certificate=child["resource_certificate"], parent_stage_sum=old_sum, candidate_stage_sum=new_sum,
            fixed_shell_sum=shell, parent_actual_objective=parent["actual_objective"],
            candidate_actual_objective=child["actual_objective"],
            actual_saving=parent["actual_objective"] - child["actual_objective"],
            parent_actual_peak_qubits=parent["peak_qubits"],
            candidate_actual_peak_qubits=child["peak_qubits"],
            candidate_actual_feasibility=child["actual_feasibility"],
            separator_actual_objective=report["selection"]["candidates"][0]["objective_native_gates"],
            parent_stages=[stage_summary(stage) for stage in old_stages],
            candidate_stages=[stage_summary(stage) for stage in new_stages], qrom_example=qrom_example,
            peak_feasibility="Checked only by full evaluator",
            interpretation="Parent-relative certificate; separator comparison remains separate")
        _save_checked(output / "worked_certificate.json", example)
    identifiers = {}
    for name, values in (("candidate_audit", candidate_rows),
                         ("stage_ledgers", [registry[k] for k in sorted(registry)]),
                         ("case_details", case_records)):
        encoded = compact_rows(values, identifiers)
        if restore_rows(encoded, list(identifiers)) != values:
            raise AssertionError("Evidence identifier interning failed to round-trip")
        compressed_rows(output / (name + ".jsonl.gz"), encoded)
    compressed_rows(output / "identifiers.jsonl.gz", [dict(identifiers=list(identifiers))])
    _save_checked(output / "operation_metrics.json", dict(rows=operations))
    _save_checked(output / "certificate_summary.json", dict(**totals,
        checked_bound_interval_width=0 if totals["checked_predictions"] else None,
        interpretation="Soundness checks cover evaluated predictions. Unevaluated certificates rely on the proof, not empirical validation."))
    summary = _read_checked(study / "summary.json")
    _save_checked(output / "comparison_details.json", summary)
    native = json.loads((study / "preflight/native_validation/validation.json").read_text())
    _save_checked(output / "native_validation.json", native)
    provenance = dict(study_manifest=manifest, runtime=runtime,
        compiled_identity_format="qnai.compiled_stage_identity.v2",
        original_case_sha256=hashes,
        original_checkpoint_sha256=checkpoint_hashes,
        export_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        raw_datasets_included=False, expanded_circuits_included=False,
        compressed_evidence_encoding="Lossless {$id: index} references into identifiers.jsonl.gz; use restore_rows",
        scope="Completed current-policy real-data pilot only; no historical counts relabeled")
    provenance["evidence_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir()) if p.is_file() and p.name != "provenance.json"}
    _save_checked(output / "provenance.json", provenance)
    print(json.dumps(totals, sort_keys=True))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.study, args.output)


if __name__ == "__main__":
    main()
