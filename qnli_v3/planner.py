from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import signal
import threading
import time

from qiskit import qpy

from .circuits import build_point, build_range
from .model import BuilderConfig, Records, build_snapshot
from .resources import ResourceLimit, native_compile
from .primitives import emission_limits


@dataclass(frozen=True)
class CandidateSpec:
    fanouts: tuple = (4,)
    leaf_capacity: int = 16
    precisions: tuple = (8,)
    learned: bool = True
    access: str = "direct"
    tile_core: int = 1
    compression: str = "raw"
    max_window: int | None = None
    layout: dict | None = None
    correction: str = "binary"
    traversal: str = "path"
    lookup: str = "direct"
    swap_size: int = 1
    preparation: str = "compact"
    max_depth: int | None = None
    precision_policy: str = "auto"

    def __post_init__(self):
        BuilderConfig(fanouts=self.fanouts, leaf_capacity=self.leaf_capacity, precisions=self.precisions,
                      max_window=self.max_window, max_depth=self.max_depth, precision_policy=self.precision_policy)
        if self.access not in ("direct", "tile") or self.compression not in ("raw", "prefix", "delta"):
            raise ValueError("Invalid memory candidate")
        if isinstance(self.tile_core, bool) or not isinstance(self.tile_core, int) or self.tile_core < 1:
            raise ValueError("tile_core must be a positive integer")
        if type(self.learned) is not bool:
            raise ValueError("learned must be a Boolean")
        if self.correction not in ("binary", "count") or self.traversal not in ("path", "full_id", "level_id"):
            raise ValueError("Unsupported correction or traversal candidate")
        if self.lookup not in ("direct", "select_swap"):
            raise ValueError("Unsupported coherent memory loader")
        if isinstance(self.swap_size, bool) or not isinstance(self.swap_size, int) or self.swap_size < 1 or self.swap_size & (self.swap_size - 1):
            raise ValueError("swap_size must be a positive power of two")
        if self.preparation not in ("compact", "recursive", "calibrated"):
            raise ValueError("Unsupported range preparation")
        if self.layout is not None:
            from .model import LayoutSpec
            LayoutSpec.from_dict(self.layout)

    @property
    def identifier(self):
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode()).hexdigest()


def candidate_cost(result):
    if not result.get("status", "").startswith("CERTIFIED_FEASIBLE"):
        return None
    return (result["objective_native_gates"], result["peak_qubits"],
            result["objective_depth"], result["classical_storage_bytes"], result["canonical_layout_identifier"])


@contextmanager
def bounded_time(seconds):
    if seconds is None:
        yield
        return
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Case timeout must be a finite positive number or None")
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("Bounded compilation must run on the main thread")
    previous = signal.getsignal(signal.SIGALRM)
    if signal.getitimer(signal.ITIMER_REAL)[0] > 0:
        raise ValueError("A candidate time limit cannot replace an existing process timer")
    def timeout(signum, frame):
        raise ResourceLimit("Candidate construction/compilation timeout")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate_candidate(records, spec, output, epsilon=1e-6, point_calls=1, range_calls=1,
                       max_qubits=1024, max_native_gates=3_000_000,
                       max_logical_gates=1_000_000, case_timeout=120, save_circuits=False):
    if not isinstance(records, Records) or not isinstance(spec, CandidateSpec):
        raise ValueError("Expected Records and CandidateSpec")
    for name, count in (("point_calls", point_calls), ("range_calls", range_calls)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if point_calls + range_calls == 0:
        raise ValueError("The workload must contain at least one query")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Candidate output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = {"spec": asdict(spec), "status": "PENDING", "operations": {},
              "point_calls": point_calls, "range_calls": range_calls,
              "epsilon_scope": "TOTAL_RANGE_WORKLOAD_STATE_ERROR",
              "application_epsilon": epsilon, "canonical_layout_identifier": spec.identifier}
    try:
        with bounded_time(case_timeout):
            build_started = time.perf_counter()
            if not math.isfinite(epsilon) or not 0 < epsilon < 1:
                raise ValueError("Application epsilon must lie strictly between zero and one")
            call_epsilon = epsilon if range_calls <= 1 else math.nextafter(epsilon / range_calls, 0)
            result["per_range_call_epsilon"] = call_epsilon
            config = BuilderConfig(fanouts=spec.fanouts, leaf_capacity=spec.leaf_capacity,
                                   precisions=spec.precisions, epsilon=call_epsilon,
                                   max_qubits=max_qubits, max_native_gates=max_native_gates,
                                   max_window=spec.max_window, max_depth=spec.max_depth,
                                   precision_policy=spec.precision_policy)
            layout = None
            if spec.layout is not None:
                from .model import LayoutSpec
                layout = LayoutSpec.from_dict(spec.layout)
            timing = {}
            snapshot = build_snapshot(records, config=config, learned=spec.learned,
                                      layout=layout, timing_sink=timing)
            result["classical_build_seconds"] = time.perf_counter() - build_started
            result["construction_timing"] = timing
            snapshot.save(output / "snapshot.json")
            result["snapshot_hash"] = snapshot.snapshot_hash
            from .model import predictor_diagnostics
            result["predictor_diagnostics"] = predictor_diagnostics(snapshot)
            if spec.precision_policy == "auto" and result["predictor_diagnostics"]["slope_underflows"]:
                raise ValueError("Automatic precision lost a positive fitted slope")
            memory = dict(access=spec.access, tile_core=spec.tile_core, compression=spec.compression,
                          correction=spec.correction, traversal=spec.traversal,
                          lookup=spec.lookup, swap_size=spec.swap_size)
            for operation, calls in (("point", point_calls), ("range", range_calls)):
                if not calls:
                    continue
                emission_start = time.perf_counter()
                with emission_limits(max_qubits=max_qubits, max_gates=max_logical_gates):
                    query = build_point(snapshot, **memory) if operation == "point" else build_range(snapshot, preparation=spec.preparation, **memory)
                emission_seconds = time.perf_counter() - emission_start
                if max_qubits is not None and query.circuit.num_qubits > max_qubits:
                    raise ResourceLimit(f"{operation} uses {query.circuit.num_qubits} qubits, cap {max_qubits}")
                synthesis_budget = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", epsilon)
                compiled, metrics = native_compile(query.circuit, epsilon=synthesis_budget,
                                                   max_gates=max_native_gates,
                                                   max_logical_gates=max_logical_gates)
                metrics["emission_seconds"] = emission_seconds
                metrics["registers"] = query.registers
                metrics["query_metadata"] = query.metadata
                metrics["private_initialization"] = "ZERO"
                from .memory import analyze_layout
                metrics["layout_metadata"] = analyze_layout(snapshot, memory, query=query)
                if operation == "range":
                    logical = query.metadata["preparation"]["logical_state_error_bound"]
                    metrics["end_to_end_state_error_bound"] = math.nextafter(
                        logical + metrics["synthesis_operator_error_bound"], math.inf)
                    if metrics["end_to_end_state_error_bound"] > call_epsilon:
                        raise ValueError("Full range error exceeds the requested application tolerance")
                result["operations"][operation] = metrics
                if save_circuits:
                    with (output / f"{operation}.qpy").open("wb") as stream:
                        qpy.dump(query.circuit, stream)
                    with (output / f"{operation}_native.qpy").open("wb") as stream:
                        qpy.dump(compiled, stream)
            result["objective_native_gates"] = sum(
                result["operations"][name]["native_gates"] * count
                for name, count in (("point", point_calls), ("range", range_calls)) if count)
            result["peak_qubits"] = max(row["peak_qubits"] for row in result["operations"].values())
            result["objective_depth"] = sum(result["operations"][name]["circuit_depth"] * count
                                             for name, count in (("point", point_calls), ("range", range_calls)) if count)
            from .memory import aggregate_storage
            result["classical_storage"] = aggregate_storage([row["layout_metadata"] for row in result["operations"].values()])
            result["classical_storage_bytes"] = result["classical_storage"]["total_bytes"]
            call_bound = result["operations"].get("range", {}).get("end_to_end_state_error_bound", 0.0)
            result["total_range_workload_state_error_bound"] = math.nextafter(range_calls * call_bound, math.inf) if call_bound else 0.0
            if result["total_range_workload_state_error_bound"] > epsilon:
                raise ValueError("Composed range workload exceeds the application error budget")
            result["status"] = "CERTIFIED_FEASIBLE"
    except (ValueError, ResourceLimit, OverflowError, RuntimeError) as error:
        result["status"] = "REJECTED"
        result["reason"] = str(error)
    result["total_construction_seconds"] = time.perf_counter() - started
    _write_json(output / "result.json", result)
    return result


def plan(records, specs, output, candidate_limit=128, provenance=None, proposal_report=None,
         refinement_policy=None, refinement_budget=0, **settings):
    specs = list(specs)
    if isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int) or candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    if not specs or not any(not spec.learned for spec in specs):
        raise ValueError("Include at least one separator baseline in the candidate set")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Plan output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    if provenance is not None:
        _write_json(output / "provenance.json", provenance)
    _write_json(output / "records.json", records.to_dict())
    _write_json(output / "proposed_candidates.json", {
        "candidate_specs": [dict(candidate_id=i, identifier=spec.identifier, spec=asdict(spec)) for i, spec in enumerate(specs)],
        "generation_policy": proposal_report,
        "evaluation_limit": candidate_limit,
    })
    report = {"format": "qnli_v3.plan.v1", "records_fingerprint": records.fingerprint,
              "settings": settings, "candidate_limit": candidate_limit,
              "proposed_candidates": len(specs), "evaluated": [],
              "scope": "finite recorded candidate set; no global optimality claim",
              "hardware_throughput": None, "throughput_status": "NOT_MEASURED",
              "tie_break_order": ["native_gates", "peak_qubits", "workload_depth", "classical_storage_bytes", "canonical_layout_identifier"]}
    baselines = [(i, spec) for i, spec in enumerate(specs) if not spec.learned]
    learned = [(i, spec) for i, spec in enumerate(specs) if spec.learned]
    ordered = []
    for index in range(max(len(baselines), len(learned))):
        if index < len(baselines):
            ordered.append(baselines[index])
        if index < len(learned):
            ordered.append(learned[index])
    best = None
    by_identifier = {}

    def record(original_index, spec):
        nonlocal best
        candidate = evaluate_candidate(records, spec, output / f"candidate_{original_index:04d}", **settings)
        candidate["candidate_id"] = original_index
        report["evaluated"].append(candidate)
        by_identifier[spec.identifier] = candidate
        if candidate["status"].startswith("CERTIFIED_FEASIBLE"):
            key = candidate_cost(candidate)
            if best is None or key < best[0]:
                best = key, original_index
        report["selected_candidate"] = None if best is None else best[1]
        report["status"] = "NO_CERTIFIED_FEASIBLE_CANDIDATE" if best is None else "SELECTED"
        report["omitted_by_candidate_limit"] = len(specs) - len(report["evaluated"])
        report["evaluated_by_technique"] = {
            "separator": sum(not row["spec"]["learned"] for row in report["evaluated"]),
            "learned": sum(row["spec"]["learned"] for row in report["evaluated"]),
        }
        _write_json(output / "plan.json", report)
        return candidate

    if isinstance(refinement_budget, bool) or not isinstance(refinement_budget, int) or refinement_budget < 0:
        raise ValueError("refinement_budget must be a nonnegative integer")
    seed_count = min(len(ordered), 2 if baselines and learned else 1)
    reserve = min(refinement_budget, max(0, candidate_limit - seed_count)) if refinement_policy is not None else 0
    initial_count = candidate_limit - reserve
    for original_index, spec in ordered[:initial_count]:
        record(original_index, spec)
    if best is None:
        for original_index, spec in ordered[initial_count:candidate_limit]:
            record(original_index, spec)
    if best is not None and reserve:
        from .adaptive import refine_layouts
        from .model import Snapshot, layout_from_snapshot
        selected_id = best[1]
        selected_spec = specs[selected_id]
        snapshot = Snapshot.load(output / f"candidate_{selected_id:04d}" / "snapshot.json")
        initial = layout_from_snapshot(snapshot)

        def evaluate_layout(layout):
            if layout.root == initial.root:
                return by_identifier[selected_spec.identifier]
            def has_model(node):
                return node.learned is not False or any(has_model(child) for child in node.children)
            candidate_spec = replace(selected_spec, layout=layout.to_dict(), learned=has_model(layout.root))
            if candidate_spec.identifier in by_identifier:
                return by_identifier[candidate_spec.identifier]
            if len(report["evaluated"]) >= candidate_limit:
                return {"status": "REJECTED", "reason": "GLOBAL_CANDIDATE_EVALUATION_BUDGET"}
            candidate_id = len(specs)
            specs.append(candidate_spec)
            report["proposed_candidates"] = len(specs)
            _write_json(output / "proposed_candidates.json", {
                "candidate_specs": [dict(candidate_id=i, identifier=row.identifier, spec=asdict(row)) for i, row in enumerate(specs)],
                "generation_policy": proposal_report, "evaluation_limit": candidate_limit})
            return record(candidate_id, candidate_spec)

        refined = refine_layouts(records, [initial], evaluate_layout, refinement_policy)
        report["resource_aware_refinement"] = refined.report
        _write_json(output / "plan.json", report)
    return report
