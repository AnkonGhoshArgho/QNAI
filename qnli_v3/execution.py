import json
import hashlib
import math
from pathlib import Path
import platform
import statistics
import time

from .circuits import build_point, build_range
from .model import Snapshot
from .planner import ResourceLimit, _write_json, bounded_time
from .validation import SimulationLimit, ideal_range, pack, permutation, point_answer, sparse_evolve, state_error
from .workloads import query_workload


def rebuild_query(snapshot, result, operation):
    memory = {name: result["spec"].get(name, default) for name, default in
              (("access", "direct"), ("tile_core", 1), ("compression", "raw"),
               ("correction", "binary"), ("traversal", "path"), ("lookup", "direct"), ("swap_size", 1))}
    if operation == "point":
        return build_point(snapshot, **memory)
    metadata = result["operations"]["range"]["query_metadata"]["preparation"]
    phase_plan = metadata.get("phase_plan")
    return build_range(snapshot, preparation=result["spec"].get("preparation", "recursive"),
                       qsvt_plan=phase_plan, **memory)


def measure_candidate(folder, output, *, query_count=8, query_seed=42, repetitions=3,
                      warmup=1, max_logical_gates=200000, timeout=120, max_states=200000):
    for name, value, minimum in (("repetitions", repetitions, 1), ("warmup", warmup, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid {name}")
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise ValueError("Timing output must be a new file")
    snapshot = Snapshot.load(folder / "snapshot.json")
    root = Path(__file__).resolve().parents[1]
    for parent in (folder, *folder.parents):
        provenance_path = parent / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text())
            for name, digest in provenance.get("source_hashes", {}).items():
                if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("Timing requires the implementation recorded by the frozen run")
            break
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "CERTIFIED_FEASIBLE" or result["snapshot_hash"] != snapshot.snapshot_hash:
        raise ValueError("Timing requires a completed matching snapshot and result")
    workload = query_workload(snapshot.records, query_count, query_seed)
    report = {"format": "qnli_v3.cpu_execution.v1", "snapshot_hash": snapshot.snapshot_hash,
              "workload": workload, "operations": {}, "repetitions": repetitions, "warmup": warmup,
              "python": platform.python_version(), "machine": platform.machine(),
              "platform": platform.platform(), "processor": platform.processor(),
              "backend": "QNLI logical permutation / sparse amplitude interpreter",
              "timed_scope": "classical simulation of complete logical query circuit and state initialization",
              "excluded": ["training", "circuit construction", "native compilation", "answer verification"],
              "hardware_throughput": None, "hardware_throughput_status": "NOT_MEASURED"}
    for operation in result["operations"]:
        metrics = result["operations"][operation]
        if metrics["logical_gates"] > max_logical_gates:
            report["operations"][operation] = dict(status="SKIPPED_GATE_CAP", throughput_queries_per_second=None)
            continue
        try:
            with bounded_time(timeout):
                query = rebuild_query(snapshot, result, operation)
                circuit, registers = query.circuit, query.registers
                if len(circuit.data) != metrics["logical_gates"] or circuit.num_qubits != metrics["logical_qubits"]:
                    raise ValueError("Timed circuit differs from the frozen resource record")
                if operation == "point":
                    inputs = [pack(registers["query"], value) for value in workload["points"]]
                    expected = [source | pack(registers["answer"], point_answer(snapshot.records, value))
                                for source, value in zip(inputs, workload["points"])]
                    def execute():
                        return [permutation(circuit, source) for source in inputs]
                    def verify(values):
                        if values != expected:
                            raise ValueError("Timed point execution failed exact full-wire validation")
                else:
                    inputs = [pack(registers["lower"], row["lower"]) | pack(registers["upper"], row["upper"])
                              for row in workload["ranges"]]
                    expected = [ideal_range(query, snapshot, row["lower"], row["upper"]) for row in workload["ranges"]]
                    def execute():
                        return [sparse_evolve(circuit, {source: 1.0}, max_states=max_states, timeout=timeout) for source in inputs]
                    def verify(values):
                        error = max(state_error(actual, target) for actual, target in zip(values, expected))
                        tolerance = metrics["query_metadata"]["preparation"]["logical_state_error_bound"] + 1e-10
                        if error > tolerance:
                            raise ValueError("Timed range execution failed full-state validation")
                verify(execute())
                for _ in range(warmup):
                    execute()
                seconds = []
                for _ in range(repetitions):
                    start = time.perf_counter()
                    values = execute()
                    seconds.append(time.perf_counter() - start)
                    verify(values)
                median = statistics.median(seconds)
                if not math.isfinite(median) or median <= 0:
                    raise ValueError("Invalid measured execution duration")
                report["operations"][operation] = dict(status="MEASURED_AND_VALIDATED", batch_seconds=seconds,
                    queries_per_batch=len(inputs), throughput_queries_per_second=len(inputs) / median,
                    median_seconds_per_query=median / len(inputs))
        except (ResourceLimit, SimulationLimit) as error:
            report["operations"][operation] = dict(status="SKIPPED_EXECUTION_LIMIT", reason=str(error),
                                                     throughput_queries_per_second=None)
        _write_json(output, report)
    _write_json(output, report)
    return report
