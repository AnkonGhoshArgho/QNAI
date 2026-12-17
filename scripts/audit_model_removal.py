import argparse
import hashlib
import json
from pathlib import Path
import time

from qnai.certified_search import candidate_identity, with_models
from qnai.certified_study import PRIMARY, completed_case
from qnai.counting import count_resources, counting_backend
from qnai.crossover import MEMORY, make_workload, source_hashes, validate_classical
from qnai.profile_cache import circuit_runtime
from qnai.provable_study import _read_checked, _save_checked
from qnai.resource_bounds import ResourceModel, validate_actual
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import Snapshot
from scripts.analyze_certified_study import topology


def remove_models(snapshot):
    exact = with_models(snapshot, {node.prefix: None for node in snapshot.nodes})
    if (topology(exact.root.to_dict()) != topology(snapshot.root.to_dict()) or
            exact.path_widths != snapshot.path_widths or any(node.model for node in exact.nodes)):
        raise AssertionError("Model removal changed the frozen topology or retained a predictor")
    return exact


def audit(study, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    manifest, runtime = _read_checked(study / "manifest.json"), _read_checked(study / "runtime.json")
    if runtime["status"] not in ("COMPLETE", "COMPLETE_WITH_INCOMPLETE_CASES", "TIME_BUDGET_EXHAUSTED"):
        raise ValueError("Post-selection attribution requires a terminal study")
    if manifest["identity"]["source_hashes"] != source_hashes() or manifest["identity"]["runtime"] != circuit_runtime():
        raise ValueError("Frozen study source/runtime mismatch")
    rows = []
    for path in sorted((study / "cases").glob("*/*/wide/0/certified-learned/result.json")):
        report = completed_case(path)
        if report is None or report["evidence_scope"] != "real_nested_pilot" or not report["learned_nodes"]:
            continue
        if report["source_hashes"] != manifest["identity"]["source_hashes"] or report["runtime"] != manifest["identity"]["runtime"]:
            raise ValueError("Selected parent source/runtime mismatch")
        if not all(completed_case(path.parents[1] / arm / "result.json") for arm in PRIMARY):
            continue
        snapshot_path = path.parent / "selected_snapshot.json"
        snapshot = Snapshot.load(snapshot_path)
        if candidate_identity(snapshot) != report["selected_layout"] or snapshot.records.fingerprint != report["records_fingerprint"]:
            raise ValueError("Selected model-removal parent identity changed")
        started = time.perf_counter()
        exact = remove_models(snapshot)
        workload = make_workload(exact.records, report["query_count"], report["query_seed"])
        if workload["fingerprint"] != report["workload_fingerprint"]:
            raise ValueError("Model-removal workload mismatch")
        validation = validate_classical(exact, workload, compact=True)
        if validation["status"] != "PASS":
            raise AssertionError("Model removal changed exact query answers")
        prediction = ResourceModel(exact.records, epsilon=report["epsilon"]).analyze(exact)
        operations = {}
        for name, builder in (("point", build_point), ("range", build_range)):
            with counting_backend():
                query = builder(exact, **MEMORY) if name == "point" else builder(exact, epsilon=report["epsilon"], **MEMORY)
            allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", report["epsilon"])
            metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
            metrics["range_state_error_bound"] = (query.metadata.get("preparation", {}).get("logical_state_error_bound", 0)
                                                 + metrics["synthesis_operator_error_bound"])
            if metrics["range_state_error_bound"] > report["epsilon"]:
                raise AssertionError("Model-removal operation exceeds its error contract")
            operations[name] = metrics
        validate_actual(prediction, dict(operations=operations))
        objective = sum(metrics["native_gates"] for metrics in operations.values())
        qubits = max(metrics["peak_qubits"] for metrics in operations.values())
        rows.append(dict(dataset=report["dataset"], records=report["records"], fanout=report["fanout"],
            selected_layout=report["selected_layout"], selected_snapshot_sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
            selected_result_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), exact_layout=candidate_identity(exact),
            exact_snapshot_fingerprint=exact.snapshot_hash, height=exact.height, path_widths=exact.path_widths,
            models_removed=report["learned_nodes"], topology_and_ownership_preserved=True,
            records_fingerprint=report["records_fingerprint"], workload_fingerprint=workload["fingerprint"],
            epsilon=report["epsilon"], validation=validation, operations=operations,
            exact_objective=objective, exact_peak_qubits=qubits,
            learned_objective=report["objective_native_gates"], learned_peak_qubits=report["peak_qubits"],
            learned_to_exact_gate_ratio=report["objective_native_gates"] / objective,
            learned_to_exact_qubit_ratio=report["peak_qubits"] / qubits,
            prediction_objective=prediction["objective"], independent_full_count_validation="PASS",
            seconds=time.perf_counter() - started))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(format="qnai.postselection_model_removal.v1", source_hashes=source_hashes(), runtime=circuit_runtime(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=rows,
        scope="Post-selection model-removal diagnostics only; no additional search opportunity or changed selected winner",
        additional_snapshot_evaluations=len(rows), additional_full_operation_counts=2 * len(rows))
    _save_checked(output, result)
    print(json.dumps([dict(dataset=r["dataset"], records=r["records"], exact_gates=r["exact_objective"],
        learned_gates=r["learned_objective"], exact_qubits=r["exact_peak_qubits"], learned_qubits=r["learned_peak_qubits"]) for r in rows]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.study, args.output)


if __name__ == "__main__":
    main()
