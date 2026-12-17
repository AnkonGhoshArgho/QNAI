from __future__ import annotations

import argparse
import bisect
import cmath
import csv
from copy import deepcopy
from types import SimpleNamespace
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import qiskit

from qnli_v3.circuits import build_point, build_range
from qnli_v3.datasets import verify_source
from qnli_v3.memory import analyze_layout
from qnli_v3.model import BuilderConfig, Records, build_snapshot, plateau_points, predictor_diagnostics
from qnli_v3.planner import _write_json
from qnli_v3.resources import native_compile, _ccx_template
from qnli_v3.validation import ideal_range, pack, point_answer, sparse_evolve, state_error
from .counting import count_resources, counting_backend
from .artifacts import ANALYTICS_FORMAT, compact_metadata, compact_study, distribution, predictor_summary, remove_sampling_cache


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("native_gates", "t_count", "t_depth", "logical_gates", "circuit_depth",
           "peak_qubits", "ancillary_qubits", "qrom_native_gates", "qrom_calls",
           "prediction_native_gates", "correction_native_gates", "adjoint_replay_native_gates",
           "range_preparation_native_gates", "classical_metadata_bytes", "accounting_seconds",
           "qrom_emission_seconds", "emission_seconds")
MEMORY = dict(access="direct", compression="raw", correction="binary", traversal="path", lookup="direct")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    paths = sorted([*(ROOT / "qnli_v3").glob("*.py"), *(ROOT / "qnli_v3/phase_plans").glob("*.json"),
                    *(ROOT / "qnai").glob("*.py"), ROOT / "scripts/benchmark_crossover.py",
                    ROOT / "pyproject.toml", ROOT / "requirements.lock", ROOT / "run_qnai.sh"])
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths if path.is_file()}


def nested_ordinals(total, count, seed):
    if not 0 <= count <= total:
        raise ValueError("Nested subset size must lie within the source")
    rng, swaps = random.Random(seed), {}
    result = np.empty(count, dtype=np.uint64)
    for index in range(count):
        remaining = total - index
        draw = rng.randrange(remaining)
        result[index] = swaps.get(draw, draw)
        last = remaining - 1
        swaps[draw] = swaps.get(last, last)
        swaps.pop(last, None)
    return result


def planned_sizes(settings):
    explicit = settings.get("sizes")
    if explicit is not None:
        if not explicit or any(n <= 0 for n in explicit) or any(a >= b for a, b in zip(explicit, explicit[1:])):
            raise ValueError("Explicit sizes must be positive and strictly increasing, without duplicates")
        return list(explicit)
    sizes, size = [], settings["initial_size"]
    if size <= 0 or settings["max_size"] < size:
        raise ValueError("Initial size must be positive and no larger than the maximum size")
    while size <= settings["max_size"]:
        sizes.append(size)
        size *= 2
    return sizes


def consecutive_sizes(a, b, schedule=None, growth=2):
    if schedule is None:
        return b == growth * a
    return any(a == left and b == right for left, right in zip(schedule, schedule[1:]))


def thresholds(points, *, minimum=0.01, growth=2, schedule=None):
    if schedule is not None:
        schedule = planned_sizes(dict(sizes=schedule))
        if any(row["n"] not in schedule for row in points):
            raise ValueError("Threshold observations must belong to the planned size schedule")
    ordered = sorted(points, key=lambda row: row["n"])
    result = dict(positive_trend=None, unfiltered_positive_trend=None, crossover=None,
                  observations=len(ordered), minimum_absolute_ratio_drop=minimum,
                  no_global_monotonicity_assumed=True,
                  size_progression="explicit_schedule" if schedule is not None else "geometric",
                  growth_factor=growth if schedule is None else None,
                  scheduled_sizes=schedule)
    valid = lambda row: row.get("ratio") is not None and math.isfinite(row["ratio"])
    for index in range(len(ordered) - 2):
        a, b, c = ordered[index:index + 3]
        if not consecutive_sizes(a["n"], b["n"], schedule, growth) or not consecutive_sizes(b["n"], c["n"], schedule, growth) or not all(map(valid, (a, b, c))):
            continue
        decreases = (a["ratio"] - b["ratio"], b["ratio"] - c["ratio"])
        finding = dict(beginning=a["n"], confirmed_at=c["n"], ratios=[a["ratio"], b["ratio"], c["ratio"]])
        if all(drop > 0 for drop in decreases) and result["unfiltered_positive_trend"] is None:
            result["unfiltered_positive_trend"] = finding
        if all(drop >= minimum - 1e-12 and drop > 0 for drop in decreases) and result["positive_trend"] is None:
            result["positive_trend"] = finding
    for index in range(len(ordered) - 1):
        a, b = ordered[index:index + 2]
        if not consecutive_sizes(a["n"], b["n"], schedule, growth) or not valid(a) or not valid(b) or not a["ratio"] < 1 or not b["ratio"] < 1:
            continue
        previous = next((row for row in ordered if consecutive_sizes(row["n"], a["n"], schedule, growth)), None)
        bracket = [previous["n"], a["n"]] if previous and valid(previous) and previous["ratio"] >= 1 else None
        left_censored = a["n"] == schedule[0] if schedule is not None else index == 0
        result["crossover"] = dict(observed_at=a["n"], confirmed_at=b["n"], bracket=bracket,
                                   left_censored=left_censored,
                                   missing_predecessor=previous is None and not left_censored,
                                   statement="Observed finite-sample crossover; later reversals remain possible")
        break
    return result


def make_workload(records, count, seed):
    rng = random.Random(seed)
    limit = (1 << records.key_width) - 1
    points = [0, limit]
    while len(points) < count:
        key = records.keys[rng.randrange(records.n)] if records.n else rng.randrange(limit + 1)
        points.append(max(0, min(limit, key + rng.choice((-1, 0, 1)))))
    first, last = (records.keys[0], records.keys[-1]) if records.n else (0, limit)
    ranges = [(0, limit), (limit, 0), (first, first), (last, last)]
    while len(ranges) < count:
        if records.n:
            a, b = sorted((rng.randrange(records.n), rng.randrange(records.n)))
            ranges.append((records.keys[a], records.keys[b]))
        else:
            ranges.append(tuple(sorted((rng.randrange(limit + 1), rng.randrange(limit + 1)))))
    result = dict(points=points, ranges=ranges, seed=seed,
                  scope="Boundaries, duplicates, present/absent keys, full/singleton/reversed and random-selectivity ranges")
    result["fingerprint"] = fingerprint(result)
    return result


def validate_classical(snapshot, workload, *, compact=False):
    records, checks, witnesses = snapshot.records, 0, 0
    for node in snapshot.nodes:
        if node.model is None:
            continue
        if not node.model.certify(node.table):
            raise ValueError("Prediction-error certificate failed")
        for threshold in plateau_points(node.table, node.owned):
            expected = bisect.bisect_left(node.table, threshold)
            low, high = node.model.bounds(threshold)
            if not low <= expected <= high or node.model.correct(node.table, threshold) != expected:
                raise ValueError("Certified correction window or rank failed")
            witnesses += 1
        checks += 1
    limit = 1 << records.key_width
    probes = set(workload["points"]) | {0, limit - 1, limit, limit + 1, (1 << (records.key_width + 1)) - 1}
    if records.n <= 4096:
        probes.update(x for key in records.keys for x in (max(0, key - 1), key, min(limit, key + 1)))
    for threshold in probes:
        expected = bisect.bisect_left(records.keys, threshold) if threshold < limit else records.n if threshold == limit else 0
        if snapshot.rank(threshold) != expected:
            raise ValueError("Independent integer rank reference disagrees")
    for key in workload["points"]:
        rank = snapshot.rank(key)
        found = rank < records.n and records.keys[rank] == key
        expected = (1 | (rank << 1) | (records.payloads[rank] << (1 + records.q))) if found else 0
        if expected != point_answer(records, key):
            raise ValueError("Point-query reference disagrees")
    matches = []
    for lower, upper in workload["ranges"]:
        low = snapshot.rank(lower)
        high = snapshot.rank(upper + 1)
        count = max(0, high - low) if lower <= upper else 0
        ref_low, ref_high = bisect.bisect_left(records.keys, lower), bisect.bisect_right(records.keys, upper)
        expected = ref_high - ref_low if lower <= upper else 0
        if count != expected:
            raise ValueError("Range count disagrees with independent sorted-array reference")
        if count and not (lower <= records.keys[low] <= records.keys[high - 1] <= upper):
            raise ValueError("Range membership or endpoints failed")
        matches.append(count)
    diagnostics = predictor_summary(snapshot) if compact else predictor_diagnostics(snapshot)
    if diagnostics["slope_underflows"]:
        raise ValueError("A positive exact slope underflowed after quantization")
    return dict(status="PASS", quantum_simulation=False, certified_models=checks,
                exact_plateau_witnesses=witnesses, global_rank_reference_queries=len(probes),
                point_reference_queries=len(workload["points"]), range_reference_queries=len(matches),
                range_counts=matches, slope_diagnostics=diagnostics,
                coverage="All model certificates and plateau endpoints; sampled whole-query references for large data. This is classical validation, not large-circuit simulation.")


def validate_widths(snapshot, stages):
    rows = []
    for depth, stage in enumerate(stages):
        frontier = [node for _, node in snapshot.frontier(depth) if depth == snapshot.height or not node.is_leaf]
        fractional = stage.get("common_fractional_precision", 0)
        width = stage.get("signed_numerator_width", 0)
        for node in frontier:
            if node.model is None:
                continue
            shift = fractional - node.model.f
            a, b = node.model.A << shift, node.model.B << shift
            bound = 1 << (width - 1)
            if not -bound <= b < bound or not -bound <= a * ((1 << snapshot.records.key_width) - 1) + b < bound:
                raise ValueError("Signed prediction arithmetic can overflow")
            error_bound = 1 << (stage["signed_error_width"] - 1)
            for error in (node.model.e_low, node.model.e_high):
                if not -error_bound <= error or node.m + error >= error_bound:
                    raise ValueError("Signed correction-bound arithmetic can overflow")
        rows.append(dict(depth=depth, fractional_bits=fractional,
                         coefficient_width=stage.get("coefficient_width", 0),
                         signed_numerator_width=width, signed_error_width=stage.get("signed_error_width", 0),
                         maximum_correction_keys=stage.get("maximum_correction_keys", 0),
                         compiled_binary_probe_rounds=stage.get("maximum_correction_keys", 0).bit_length()))
    return dict(status="PASS", stages=rows,
                scope="Full native-key-domain signed numerator bound; rank/count addition is modulo its allocated width and results fit 0..N")


def preflight(output, epsilon):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = Records([0, 0, 1], [0, 1, 2], 1, 2)
    report = dict(status="RUNNING", cases=[], precision_fix=None,
                  scope="Small actual Qiskit circuits and full complex logical states. Large benchmark rows use symbolic emission and classical references.")
    guard = build_snapshot(Records([2 ** 60, 2 ** 60 + 100, 2 ** 60 + 1000], [0, 1, 2], 64, 2),
                           fanout=2, leaf_capacity=2, precision=0)
    diag = predictor_diagnostics(guard)
    if not diag["positive_exact_slopes"] or diag["slope_underflows"]:
        raise ValueError("Predictor precision preflight failed")
    report["precision_fix"] = diag
    for learned in (False, True):
        snapshot = build_snapshot(records, learned=learned,
                                  config=BuilderConfig(fanouts=(3,), leaf_capacity=1, precisions=(0,), epsilon=epsilon))
        for operation, build in (("point", build_point), ("range", build_range)):
            actual = build(snapshot, **MEMORY)
            allowance = actual.metadata.get("preparation", {}).get("native_synthesis_error_allowance", epsilon)
            native, metrics = native_compile(actual.circuit, epsilon=allowance, max_gates=None, max_logical_gates=None)
            with counting_backend():
                counted = build(snapshot, **MEMORY)
            counted_metrics = count_resources(counted, epsilon=allowance, depth_work_limit=None)
            keys = ("native_gates", "logical_gates", "peak_qubits", "t_count", "t_depth", "circuit_depth", "native_operations", "logical_operations")
            if any(metrics[key] != counted_metrics[key] for key in keys):
                raise ValueError(f"Count-only preflight disagrees for {operation}: " + str({key: [metrics[key], counted_metrics[key]] for key in keys if metrics[key] != counted_metrics[key]}))
            reference = actual.emitter.alloc_fresh(1)[0]
            initial, expected = {}, {}
            branches = [(0, 0), (0, 7), (1, 3), (1, 31)] if operation == "point" else [(0, 0), (0, 1), (1, 0), (1, 1)]
            for index, (a, b) in enumerate(branches):
                amplitude = cmath.exp(.31j * index) / 2
                ref = (index & 1) << reference
                if operation == "point":
                    source = pack(actual.registers["query"], a) | pack(actual.registers["answer"], b) | ref
                    target = pack(actual.registers["query"], a) | pack(actual.registers["answer"], b ^ point_answer(records, a)) | ref
                    expected[target] = amplitude
                else:
                    source = pack(actual.registers["lower"], a) | pack(actual.registers["upper"], b) | ref
                    for target, weight in ideal_range(actual, snapshot, a, b).items():
                        expected[target | ref] = amplitude * weight
                initial[source] = amplitude
            logical_error = state_error(sparse_evolve(actual.circuit, initial, timeout=120), expected)
            tolerance = epsilon if operation == "range" else 1e-10
            if logical_error > tolerance:
                raise ValueError("Coherent phase/cleanup preflight failed")
            native_error = None
            if operation == "point":
                native.add_register(qiskit.QuantumRegister(1, "reference"))
                native_error = state_error(sparse_evolve(native, initial, timeout=120), expected)
                if native_error > 1e-10:
                    raise ValueError("Compiled native phase/cleanup preflight failed")
            total = math.nextafter(actual.metadata["preparation"]["logical_state_error_bound"] + metrics["synthesis_operator_error_bound"], math.inf) if operation == "range" else 0.0
            if total > epsilon:
                raise ValueError("Range accuracy certificate exceeds the requested error")
            report["cases"].append(dict(learned=learned, operation=operation, status="PASS",
                exact_count_and_depth_match=True, metrics={key: counted_metrics[key] for key in keys},
                logical_complex_state_error=logical_error, native_complex_state_error=native_error,
                native_range_full_state_simulated=False, range_end_to_end_error_bound=total))
            _write_json(output / "validation.json", report)
    report["status"] = "PASS"
    _write_json(output / "validation.json", report)
    return report


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _file_identity(path):
    st = Path(path).stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def completed_operations(folder, retry=False):
    result = []
    for operation in ("point", "range"):
        path = Path(folder) / f"{operation}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row.get("status", "").startswith("COUNTED_") and not (retry and row["metrics"].get("depth_status") == "PENDING_EXACT_SCHEDULE"):
            result.append(operation)
    return result


def worker(job):
    output, started = Path(job["output"]), time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    parent_pid = os.getppid()
    progress_state = {}

    def progress(details):
        nonlocal progress_state
        progress_state = dict(details, updated_utc=datetime.now(timezone.utc).isoformat())
        _write_json(output / "progress.json", progress_state)
        print("Adaptive progress: " + json.dumps(progress_state, sort_keys=True), flush=True)

    def monitor():
        while True:
            if os.getppid() != parent_pid:
                os._exit(88)
            _write_json(output / "heartbeat.json", dict(peak_rss_bytes=_rss_bytes(), progress=progress_state))
            time.sleep(.5)

    threading.Thread(target=monitor, daemon=True).start()
    if job.get("preflight"):
        preflight(output, job["epsilon"])
        return
    try:
        if _file_identity(job["path"]) != job["source_identity"]:
            raise ValueError("Verified SOSD source changed before this worker")
        pool = np.load(job["ordinals"], mmap_mode="r")
        ordinals = np.sort(pool[:job["n"]])
        width = job["source"]["native_key_width"]
        raw = np.memmap(job["path"], dtype=f"<u{width // 8}", offset=8, mode="r", shape=(job["source"]["source_records"],))
        records = Records(tuple(map(int, raw[ordinals])), tuple(map(int, ordinals)), width, 32)
        workload = make_workload(records, job["query_count"], job["query_seed"])
        build_start, timing = time.perf_counter(), {}
        selection = None
        selected_profiles = {}
        if job["architecture"] == "learned" and job.get("layout_policy", "fixed") == "adaptive":
            from .adaptive_build import select_snapshot
            baseline_paths = {name: output.parent / "separator" / f"{name}.json" for name in ("point", "range")}
            baseline_rows = {name: json.loads(path.read_text()) for name, path in baseline_paths.items()} if all(path.exists() for path in baseline_paths.values()) else None
            snapshot, selection = select_snapshot(records, fanout=job["fanout"],
                leaf_capacity=job["leaf_capacity"], precision=job["precision"], epsilon=job["epsilon"],
                candidate_limit=job["adaptive_candidates"], model_fit_limit=job["adaptive_model_fits"],
                refinement_steps=job["adaptive_refinement_steps"], max_qubits=job["max_qubits"],
                max_native_gates=job["max_native_gates"], workload=workload,
                checkpoint_dir=output / "selection_checkpoints", progress=progress, baseline_rows=baseline_rows,
                search_policy=job.get("adaptive_search", "diverse"))
            selected_profiles = selection.pop("selected_profiles")
            _write_json(output / "adaptive_selection.json", selection)
        else:
            snapshot = build_snapshot(records, learned=job["architecture"] == "learned", timing_sink=timing,
                config=BuilderConfig(fanouts=(job["fanout"],), leaf_capacity=job["leaf_capacity"],
                                     precisions=(job["precision"],), epsilon=job["epsilon"], precision_policy="auto"))
        build_seconds = time.perf_counter() - build_start
        correctness = validate_classical(snapshot, workload, compact=True)
        topology = fingerprint([dict(span=node.span, prefix=node.prefix, table=node.table, owned=node.owned)
                                for node in sorted(snapshot.nodes, key=lambda node: node.prefix)])
        common = dict(dataset=job["dataset"], n=job["n"], fanout=job["fanout"],
                      replicate=job["replicate"], architecture=job["architecture"],
                      records_fingerprint=records.fingerprint, topology_fingerprint=topology,
                      workload_fingerprint=workload["fingerprint"], snapshot_hash=snapshot.snapshot_hash,
                      memory_backend=MEMORY, payload_width=32, key_width=width, application_epsilon=job["epsilon"],
                      layout_policy=job.get("layout_policy", "fixed"),
                      adaptive_selection=selection,
                      one_time_classical_build_seconds=build_seconds, construction_timing=timing,
                      training="ONCE_PER_SNAPSHOT_EXACT_RATIONAL_CIRCUIT_DERIVED_CLASSICAL_FIT",
                      tree_height=snapshot.height, node_count=len(snapshot.nodes),
                      leaf_occupancy_summary=distribution(node.size for node in snapshot.nodes if node.is_leaf),
                      internal_occupancy_summary=distribution(len(node.children) for node in snapshot.nodes if not node.is_leaf),
                      artifact_format=ANALYTICS_FORMAT, source_revision_id=fingerprint(source_hashes()))
        _write_json(output / "workload.json", workload)
        _write_json(output / "validation.json", correctness)
        _write_json(output / "index.json", common)
        for operation, build in (("point", build_point), ("range", build_range)):
            result_path = output / f"{operation}.json"
            if operation in job.get("completed_operations", []):
                continue
            profile = selected_profiles.get(operation)
            emission_started = time.perf_counter()
            if profile is None:
                with counting_backend():
                    query = build(snapshot, **MEMORY)
                emission_seconds = time.perf_counter() - emission_started
                allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", job["epsilon"])
                metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
            else:
                query = SimpleNamespace(metadata=profile["query_metadata"], emitter=SimpleNamespace(
                    memory_events=profile.get("memory_events", []), qrom_emission_seconds=0.0))
                metrics = deepcopy(profile["metrics"])
                metrics["cached_accounting_seconds"] = metrics["accounting_seconds"]
                metrics["accounting_seconds"] = 0.0
                metrics["construction_reuse"] = profile["cache_source"]
                metrics["cached_emission_seconds"] = profile.get("emission_seconds", metrics.get("emission_seconds"))
                emission_seconds = 0.0
            depth_requested = job["depth_work_limit"] is None or metrics["logical_gates"] <= job["depth_work_limit"]
            metrics["depth_work_limit"] = job["depth_work_limit"]
            if depth_requested and metrics.get("circuit_depth") is None:
                metrics["depth_status"] = "PENDING_EXACT_SCHEDULE"
            stages = query.metadata.get("rank", {}).get("stages", [])
            widths = profile["arithmetic"] if profile is not None else validate_widths(snapshot, stages)
            layout = profile.get("layout") if profile is not None else None
            if layout is None:
                layout = compact_metadata(analyze_layout(snapshot, MEMORY, query=query, include_snapshot_size=False))
            qrom_counts = {}
            for event in getattr(query.emitter, "memory_events", []):
                for name, count in event["qrom_operations"].items():
                    qrom_counts[name] = qrom_counts.get(name, 0) + count
            ccx = len(_ccx_template().data)
            qrom_native = sum(count * (ccx if name == "ccx" else 1) for name, count in qrom_counts.items())
            if profile is not None and "layout" in profile:
                qrom_native = profile["metrics"]["qrom_native_gates"]
            components = metrics["component_native_gates"]
            metrics.update(emission_seconds=emission_seconds,
                qrom_native_gates=qrom_native, qrom_calls=layout["qrom_calls"],
                emitted_key_probe_qrom_calls=(profile["metrics"]["emitted_key_probe_qrom_calls"] if profile is not None and "layout" in profile else sum(event["category"] == "keys" for event in getattr(query.emitter, "memory_events", []))),
                qrom_emission_seconds=getattr(query.emitter, "qrom_emission_seconds", 0.0),
                qrom_emission_timing_status="FORWARD_COUNT_ONLY_EMISSION_AND_CATALOG_ACCOUNTING; inverse replay included in total emission time",
                prediction_native_gates=components.get("prediction", 0),
                correction_native_gates=components.get("correction_and_rank", 0),
                range_preparation_native_gates=components.get("range_preparation", 0),
                classical_metadata_bytes=layout["classical_storage"]["total_bytes"] - layout["classical_storage"]["records_bytes"],
                snapshot_json_bytes=None)
            end_error = math.nextafter(query.metadata["preparation"]["logical_state_error_bound"] + metrics["synthesis_operator_error_bound"], math.inf) if operation == "range" else 0.0
            if end_error > job["epsilon"]:
                raise ValueError("Large range circuit error certificate exceeds application tolerance")
            cap_reason = "QUBIT_LIMIT" if metrics["peak_qubits"] > job["max_qubits"] else "NATIVE_GATE_LIMIT" if job["max_native_gates"] and metrics["native_gates"] > job["max_native_gates"] else None
            result = dict(common, operation=operation, status="COUNTED_OVER_RESOURCE_LIMIT" if cap_reason else "COUNTED_VALIDATED",
                          cap_reason=cap_reason, metrics=metrics, arithmetic=widths,
                          layout=layout, query_metadata=query.metadata, correctness_status="PASS",
                          end_to_end_state_error_bound=end_error, peak_worker_rss_bytes=_rss_bytes(),
                          worker_elapsed_seconds=time.perf_counter() - started,
                          interpretation="Exact gate totals for this fixed implementation; no large-circuit execution or hardware throughput is measured")
            _write_json(result_path, result)
            print(f"{job['dataset']} N={job['n']} fanout={job['fanout']} {job['architecture']} {operation}: {metrics['native_gates']:,} native gates, {metrics['peak_qubits']:,} qubits", flush=True)
        for operation, build in (("point", build_point), ("range", build_range)):
            result_path = output / f"{operation}.json"
            result = json.loads(result_path.read_text())
            if result["metrics"]["depth_status"] != "PENDING_EXACT_SCHEDULE":
                continue
            reemission = time.perf_counter()
            with counting_backend():
                query = build(snapshot, **MEMORY)
            result["metrics"]["depth_reemission_seconds"] = time.perf_counter() - reemission
            allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", job["epsilon"])
            scheduled = count_resources(query, epsilon=allowance, depth_work_limit=job["depth_work_limit"])
            if scheduled["native_gates"] != result["metrics"]["native_gates"] or scheduled["peak_qubits"] != result["metrics"]["peak_qubits"]:
                raise ValueError("Depth re-emission changed gate or qubit totals")
            for key in ("circuit_depth", "t_depth", "depth_status"):
                result["metrics"][key] = scheduled[key]
            result["metrics"]["exact_depth_scheduling_seconds"] = scheduled["accounting_seconds"]
            result["metrics"]["accounting_seconds"] += scheduled["accounting_seconds"]
            result["worker_elapsed_seconds"] = time.perf_counter() - started
            _write_json(result_path, result)
        if _file_identity(job["path"]) != job["source_identity"]:
            raise ValueError("SOSD source changed while constructing a benchmark row")
        _write_json(output / "worker.json", dict(status="COMPLETE", elapsed_seconds=time.perf_counter() - started,
                                                peak_rss_bytes=_rss_bytes()))
    except Exception as error:
        _write_json(output / "worker.json", dict(status="FAILED", error_type=type(error).__name__, reason=str(error),
                                                elapsed_seconds=time.perf_counter() - started, peak_rss_bytes=_rss_bytes()))
        raise


def ratio_rows(rows):
    pairs = {}
    for row in rows:
        if not row.get("status", "").startswith("COUNTED_"):
            continue
        key = tuple(row[name] for name in ("dataset", "replicate", "fanout", "n", "operation"))
        pairs.setdefault(key, {})[row["architecture"]] = row
    result = []
    for key, pair in sorted(pairs.items()):
        if set(pair) != {"learned", "separator"}:
            continue
        a, b = pair["learned"], pair["separator"]
        matched = ("records_fingerprint", "workload_fingerprint", "memory_backend",
                   "payload_width", "key_width", "application_epsilon")
        if any(a[field] != b[field] for field in matched):
            raise ValueError("Refusing an unmatched resource ratio")
        policy = a.get("layout_policy", "fixed")
        if policy != b.get("layout_policy", "fixed") or (policy == "fixed" and a["topology_fingerprint"] != b["topology_fingerprint"]):
            raise ValueError("Refusing an unmatched layout policy or fixed topology")
        row = dict(zip(("dataset", "replicate", "fanout", "n", "operation"), key))
        row["ratio_definition"] = "learned / separator"
        row["layout_policy"] = policy
        row["separator_tree_height"] = b.get("tree_height")
        row["selected_tree_height"] = a.get("tree_height")
        for metric in METRICS:
            x, y = a["metrics"].get(metric), b["metrics"].get(metric)
            row[metric] = x / y if isinstance(x, (int, float)) and isinstance(y, (int, float)) and y > 0 else None
        row["gate_saving_with_more_qubits"] = row["native_gates"] < 1 and row["peak_qubits"] > 1
        row["both_within_resource_limits"] = a["status"] == b["status"] == "COUNTED_VALIDATED"
        result.append(row)
    return result


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        if not fields:
            return
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def explain_costs(rows, *, schedule=None):
    pairs = {}
    for row in rows:
        key = tuple(row[name] for name in ("dataset", "replicate", "fanout", "operation", "n"))
        pairs.setdefault(key, {})[row["architecture"]] = row
    explanations, previous = [], {}
    for key, pair in sorted(pairs.items()):
        if set(pair) != {"learned", "separator"}:
            continue
        learned, baseline = pair["learned"], pair["separator"]
        denominator = baseline["metrics"]["native_gates"]
        if denominator <= 0:
            continue
        a, b = learned["metrics"]["component_native_gates"], baseline["metrics"]["component_native_gates"]
        if sum(a.values()) != learned["metrics"]["native_gates"] or sum(b.values()) != denominator:
            raise ValueError("Component totals do not partition the full native gate count")
        components = sorted(set(a) | set(b))
        contribution = {name: a.get(name, 0) / denominator for name in components}
        overhead = {name: (a.get(name, 0) - b.get(name, 0)) / denominator for name in components}
        dominant = max(components, key=lambda name: abs(overhead[name])) if components else None
        result = dict(zip(("dataset", "replicate", "fanout", "operation", "n"), key),
                      gate_ratio=learned["metrics"]["native_gates"] / denominator,
                      normalized_learned_components=contribution, normalized_overhead_components=overhead,
                      largest_absolute_overhead_component=dominant,
                      maximum_signed_numerator_width=max((stage["signed_numerator_width"] for stage in learned.get("arithmetic", {}).get("stages", [])), default=0),
                      forward_probe_rounds=sum(stage["compiled_binary_probe_rounds"] for stage in learned.get("arithmetic", {}).get("stages", [])) * (2 if key[3] == "range" else 1),
                      previous_doubling=None, previous_size=None, ratio_change=None, normalized_component_changes=None)
        earlier = previous.get(key[:4])
        if earlier and consecutive_sizes(earlier["n"], key[4], schedule):
            names = set(contribution) | set(earlier["normalized_learned_components"])
            result.update(previous_size=earlier["n"],
                          previous_doubling=earlier["n"] if earlier["n"] * 2 == key[4] else None,
                          ratio_change=result["gate_ratio"] - earlier["gate_ratio"],
                          normalized_component_changes={name: contribution.get(name, 0) - earlier["normalized_learned_components"].get(name, 0) for name in sorted(names)})
        previous[key[:4]] = result
        explanations.append(result)
    return explanations


def _plot(path, ratios, metric, schedule=None):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(path).parent / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(path).parent / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    groups = {}
    for row in ratios:
        if row.get(metric) is not None:
            groups.setdefault((row["dataset"], row["fanout"], row["operation"], row["replicate"]), []).append(row)
    fig, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for key, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda row: row["n"])
        label = f'{key[0].split("_")[0]} f={key[1]} {key[2]} subset={key[3]}'
        line, = axis.plot([row["n"] for row in ordered], [row[metric] for row in ordered],
                          marker="o", linestyle="none", label=label)
        for a, b in zip(ordered, ordered[1:]):
            if consecutive_sizes(a["n"], b["n"], schedule):
                axis.plot([a["n"], b["n"]], [a[metric], b[metric]], color=line.get_color())
    axis.axhline(1, color="gray", linestyle="--", linewidth=1)
    axis.set(xscale="log", xlabel="Dataset size", ylabel="QNAI / separator", title=metric.replace("_", " "))
    axis.set_ylim(bottom=0)
    axis.grid(alpha=.2)
    if groups:
        axis.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1, 1))
    else:
        axis.text(.5, .5, "No completed matched comparisons", transform=axis.transAxes, ha="center")
    fig.savefig(path, metadata={"Date": None})
    fig.savefig(Path(path).with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def summarize(output, minimum=0.01):
    output = Path(output)
    manifest_path = output / "manifest.json"
    settings = json.loads(manifest_path.read_text())["settings"] if manifest_path.exists() else {}
    schedule = settings.get("sizes")
    rows = [json.loads(path.read_text()) for path in sorted((output / "cases").glob("*/*/*/*/*/*.json"))
            if path.name in ("point.json", "range.json")]
    ratios = ratio_rows(rows)
    groups = {}
    for row in ratios:
        for metric in METRICS:
            key = (row["dataset"], row["replicate"], row["fanout"], row["operation"], metric)
            groups.setdefault(key, []).append(dict(n=row["n"], ratio=row[metric]))
    findings = []
    for key, points in sorted(groups.items()):
        findings.append(dict(zip(("dataset", "replicate", "fanout", "operation", "metric"), key),
                             **thresholds(points, minimum=minimum, schedule=schedule)))
    raw = [dict(dataset=row["dataset"], replicate=row["replicate"], fanout=row["fanout"], n=row["n"],
                operation=row["operation"], architecture=row["architecture"], status=row["status"],
                **{metric: row["metrics"].get(metric) for metric in METRICS},
                    depth_status=row["metrics"].get("depth_status"), tree_height=row["tree_height"],
                one_time_classical_build_seconds=row["one_time_classical_build_seconds"])
           for row in rows]
    _write_json(output / "results.json", dict(rows=rows, ratio_definition="learned / separator"))
    _write_json(output / "ratios.json", ratios)
    _write_json(output / "thresholds.json", findings)
    _csv(output / "results.csv", raw)
    _csv(output / "ratios.csv", ratios)
    _csv(output / "thresholds.csv", findings)
    breakdown = [dict(dataset=row["dataset"], n=row["n"], replicate=row["replicate"], fanout=row["fanout"],
                      architecture=row["architecture"], operation=row["operation"],
                      **row["metrics"]["component_native_gates"],
                      adjoint_replay_overlapping=row["metrics"]["adjoint_replay_native_gates"]) for row in rows]
    _csv(output / "components.csv", breakdown)
    explanations = explain_costs(rows, schedule=schedule)
    _write_json(output / "cost_explanations.json", explanations)
    _csv(output / "cost_explanations.csv", explanations)
    if manifest_path.exists():
        existing = {(row["dataset"], row["fanout"], row["n"], row["architecture"], row["operation"]): row
                    for row in rows if row["replicate"] == 0}
        coverage = []
        for size in planned_sizes(settings):
            for dataset in settings["datasets"]:
                for fanout in settings["fanouts"]:
                    for architecture in ("separator", "learned"):
                        for operation in ("point", "range"):
                            key = (dataset, fanout, size, architecture, operation)
                            row = existing.get(key)
                            folder = output / "cases" / dataset / "subset_0" / f"fanout_{fanout}" / str(size) / architecture
                            failure_path = folder / "worker.json"
                            failure = json.loads(failure_path.read_text()) if failure_path.exists() else {}
                            coverage.append(dict(zip(("dataset", "fanout", "n", "architecture", "operation"), key),
                                status=row["status"] if row else failure.get("status", "NOT_RUN"),
                                reason=row.get("cap_reason") if row else failure.get("reason", "No completed result; inspect runtime.json for time/resource/interruption details")))
        _csv(output / "configuration_status.csv", coverage)
        _write_json(output / "configuration_status.json", coverage)
    for metric in ("native_gates", "peak_qubits", "t_count"):
        _plot(output / f"ratio_{metric}.svg", ratios, metric, schedule=schedule)
    conclusions = ["QNAI crossover benchmark", "", "Ratios are learned / separator for identical data, partitions, payloads, query interfaces and direct QROM.",
                   "Training is performed once per classical snapshot and excluded from quantum query gate totals. No hardware throughput is inferred.",
                   "Large rows are symbolic counts of this implementation, validated against small emitted circuits. They are not quantum simulation measurements.",
                   "Missing depths are explicitly marked when exact native scheduling exceeds its configured work limit. Bounds are retained in raw JSON.", ""]
    if schedule is not None:
        conclusions.append("Explicit size schedule: " + ", ".join(map(str, schedule)) + ". Trend and crossover confirmation use consecutive planned sizes, not dataset doublings. All listed sizes remain scheduled after a crossover.")
    primary = [row for row in findings if row["metric"] == "native_gates"]
    for row in primary:
        label = f'{row["dataset"]}, fanout {row["fanout"]}, {row["operation"]}, subset {row["replicate"]}'
        conclusions.append(label + ": " + (f'Observed gate crossover at {row["crossover"]["observed_at"]}, confirmed at {row["crossover"]["confirmed_at"]}.' if row["crossover"] else "No confirmed gate crossover in completed matched sizes."))
    if not primary:
        conclusions.append("No complete matched comparison is available yet.")
    tradeoffs = [row for row in ratios if row["gate_saving_with_more_qubits"]]
    conclusions.append(f"Gate savings with increased qubits occur in {len(tradeoffs)} completed matched configurations. These are trade-offs, not overall superiority.")
    for row in explanations:
        prefix = f'{row["dataset"]}, fanout {row["fanout"]}, {row["operation"]}, subset {row["replicate"]}, N={row["n"]}'
        name = row["largest_absolute_overhead_component"]
        if name:
            conclusions.append(f'{prefix}: gate ratio {row["gate_ratio"]:.4f}. Largest absolute component overhead is {name}: {row["normalized_overhead_components"][name]:+.4f} times baseline total gates.')
        changes = row["normalized_component_changes"]
        if changes:
            leading = max(changes, key=lambda name: abs(changes[name]))
            conclusions.append(f'From N={row["previous_size"]} to {row["n"]}, the ratio changed {row["ratio_change"]:+.4f}. The largest component contribution was {leading}: {changes[leading]:+.4f}. All component changes sum to the ratio change.')
    conclusions += ["", "Interpretation: inspect components.csv and each index.json/validation.json. Width-driven prediction cost, correction rounds, QROM decoder/data gates and range preparation are counted explicitly. A changing ratio alone does not identify its cause.",
                    "The layout policy is recorded in each row. Adaptive runs compare complete selected circuits against the balanced separator fallback, allowing different topologies. Fixed runs preserve matched topology. Neither establishes a global optimum or universal crossover."]
    (output / "conclusions.txt").write_text("\n".join(conclusions) + "\n")
    return ratios, findings


def _run_worker(job, deadline, max_rss_gb, log, heartbeat=None):
    job_path = Path(job["output"]) / "job.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(job_path, job)
    started = time.perf_counter()
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    heartbeat_path = Path(job["output"]) / "heartbeat.json"
    heartbeat_path.unlink(missing_ok=True)
    with Path(log).open("a") as stream:
        process = subprocess.Popen([sys.executable, "-m", "qnai.crossover", "--worker", str(job_path)],
                                   stdout=stream, stderr=subprocess.STDOUT, env=env)
        reason = None
        try:
            while process.poll() is None:
                if heartbeat is not None:
                    heartbeat()
                if time.monotonic() >= deadline:
                    reason = "TIME_BUDGET_EXHAUSTED"
                    break
                if max_rss_gb:
                    rss = json.loads(heartbeat_path.read_text())["peak_rss_bytes"] if heartbeat_path.exists() else 0
                    if rss > max_rss_gb * 1024 ** 3:
                        reason = "RSS_LIMIT_EXCEEDED"
                        break
                time.sleep(.25)
        except KeyboardInterrupt:
            reason = "INTERRUPTED"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    event = dict(status=reason or ("COMPLETE" if process.returncode == 0 else "FAILED"),
                exit_code=process.returncode, elapsed_seconds=time.perf_counter() - started,
                output=str(Path(job["output"]).relative_to(Path(log).parent)))
    if reason:
        _write_json(Path(job["output"]) / "worker.json", event)
    return event


def _parser():
    parser = argparse.ArgumentParser(prog="qnai crossover", description="Adaptive real-SOSD QNAI/separator crossover study; no assumed crossover")
    parser.add_argument("--books", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/books_200M_uint32")
    parser.add_argument("--facebook", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/fb_200M_uint64")
    parser.add_argument("--datasets", nargs="+", choices=("books", "facebook"), default=["books", "facebook"])
    parser.add_argument("--initial-size", type=int, default=1024)
    parser.add_argument("--max-size", type=int, default=1048576)
    parser.add_argument("--sizes", type=int, nargs="+", help="Strictly increasing record counts. Overrides initial/max size and tests every listed size unless time/resource limits intervene")
    parser.add_argument("--fanouts", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--leaf-capacity", type=int, default=16)
    parser.add_argument("--layout-policy", choices=("adaptive", "fixed"), default="adaptive", help="Adaptive construction permits certified learned leaves larger than leaf-capacity; fixed reproduces the old matched-tree experiment")
    parser.add_argument("--adaptive-candidates", type=int, default=8, help="Maximum complete layouts costed, including separator fallback")
    parser.add_argument("--adaptive-search", "--search-policy", choices=("diverse", "legacy", "provable", "certified-learned"), default="diverse")
    parser.add_argument("--adaptive-model-fits", type=int, default=1000000, help="Maximum fits across diverse search, or in each phase of legacy search")
    parser.add_argument("--adaptive-refinement-steps", type=int, default=1)
    parser.add_argument("--precision", type=int, default=0, help="Minimum fractional precision; automatic non-underflow policy always applies")
    parser.add_argument("--epsilon", type=float, default=1e-10)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--query-seed", type=int, default=43)
    parser.add_argument("--query-count", type=int, default=64)
    parser.add_argument("--time-budget", type=float, default=1800, help="Cumulative wall seconds including earlier resumed sessions")
    parser.add_argument("--case-timeout", type=float, default=300)
    parser.add_argument("--max-rss-gb", type=float, default=8)
    parser.add_argument("--max-qubits", type=int, default=100000)
    parser.add_argument("--max-native-gates", type=int, default=0, help="0 disables the gate ceiling; full symbolic totals retained even above a configured ceiling")
    parser.add_argument("--depth-work-limit", type=int, default=2000000, help="Logical-gate work ceiling for exact native depth scheduling; 0 means no ceiling")
    parser.add_argument("--minimum-improvement", type=float, default=.01, help="Absolute ratio drop per scheduled size step (doubling by default); .01 means one percentage point")
    parser.add_argument("--confirm-subset", action="store_true", help="After a gate crossover, repeat its observed and confirmation sizes using seed+1")
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--compact-saved-results", type=Path, help="Keep analytics, remove regenerable saved data, and audit compatible storage-only source upgrades without running experiments")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.worker:
        worker(json.loads(args.worker.read_text()))
        return 0
    if args.compact_saved_results:
        event = compact_study(args.compact_saved_results, current_hashes=source_hashes(), summarizer=summarize)
        print(f"Preserved {event['preserved_operation_rows']} operation rows; compact analytics: {args.compact_saved_results}")
        return 0
    if args.summarize:
        settings = json.loads((args.summarize / "manifest.json").read_text())["settings"]
        with (args.summarize / ".study.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("The study is running and refreshes its summaries automatically")
            summarize(args.summarize, settings["minimum_improvement"])
        print(f"Updated summaries: {args.summarize}")
        return 0
    if args.sizes is not None:
        try:
            args.sizes = planned_sizes(dict(sizes=args.sizes))
        except ValueError as error:
            parser.error(str(error))
        args.initial_size, args.max_size = args.sizes[0], args.sizes[-1]
    positive = (args.initial_size, args.max_size, args.leaf_capacity, args.query_count, args.time_budget,
                args.adaptive_candidates, args.adaptive_model_fits,
                args.case_timeout, args.max_rss_gb, args.max_qubits)
    if any(value <= 0 for value in positive) or args.initial_size > args.max_size or args.precision < 0 or args.depth_work_limit < 0 or args.max_native_gates < 0:
        parser.error("Sizes, budgets, capacities and query count must be positive; precision and count limits must be nonnegative")
    if args.adaptive_refinement_steps < 0:
        parser.error("Adaptive refinement steps must be nonnegative")
    if any(fanout < 2 for fanout in args.fanouts) or not all(math.isfinite(value) for value in
            (args.time_budget, args.case_timeout, args.max_rss_gb, args.epsilon, args.minimum_improvement)) or not 0 < args.epsilon < 1 or args.minimum_improvement < 0 or min(args.sample_seed, args.query_seed) < 0:
        parser.error("Invalid fanout, error, seeds or improvement threshold")
    if args.resume and args.output:
        parser.error("Use either --output for a new study or --resume for an existing study")
    output = (args.resume or args.output or ROOT / "runs" / ("crossover_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
    settings = {key: value for key, value in vars(args).items() if key not in
                ("output", "resume", "summarize", "compact_saved_results", "worker", "time_budget", "retry_incomplete")}
    settings["books"], settings["facebook"] = str(args.books.resolve()), str(args.facebook.resolve())
    settings["depth_work_limit"] = args.depth_work_limit or None
    settings["fanouts"] = list(dict.fromkeys(args.fanouts))
    if args.sizes is None:
        settings.pop("sizes")
    hashes = source_hashes()
    if args.resume:
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest["settings"] != settings or manifest["source_hashes"] != hashes:
            parser.error("Resume requires identical scientific settings and source hashes. Repeat the original flags, and increase only --time-budget if needed.")
        state = json.loads((output / "runtime.json").read_text())
        if args.retry_incomplete:
            state["resource_stopped_series"] = {}
    else:
        if output.exists() and any(output.iterdir()):
            parser.error("New output must be empty; use --resume to preserve prior results")
        output.mkdir(parents=True, exist_ok=True)
        manifest = dict(format="qnai.crossover.v1", settings=settings, source_hashes=hashes,
                        created_utc=datetime.now(timezone.utc).isoformat(), sources={},
                        python=platform.python_version(), numpy=np.__version__, qiskit=qiskit.__version__,
                        matplotlib=version("matplotlib"),
                        hardware_throughput="NOT_MEASURED", growth_factor=None if args.sizes is not None else 2,
                        selection="Fixed matched balanced partitions. No architecture or favorable-subset selection.")
        _write_json(output / "manifest.json", manifest)
        state = dict(elapsed_seconds=0.0, workers=[], stopped_series=[], resource_stopped_series={}, skipped=[], status="STARTING")
    study_lock = (output / ".study.lock").open("a")
    try:
        fcntl.flock(study_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another process is already writing this study")
    previous_elapsed, started = state["elapsed_seconds"], time.monotonic()
    deadline = started + max(0, args.time_budget - previous_elapsed)

    def checkpoint(status="RUNNING"):
        state["status"] = status
        state["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
        if status != "RUNNING":
            removed = remove_sampling_cache(output)
            state["sampling_cache_removed_bytes"] = state.get("sampling_cache_removed_bytes", 0) + sum(item["bytes"] for item in removed)
        _write_json(output / "runtime.json", state)
        summarize(output, args.minimum_improvement)

    def launch(job):
        if source_hashes() != hashes:
            raise ValueError("Benchmark sources changed during execution; refusing mixed-version evidence")
        def heartbeat():
            state["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
            state["active_worker"] = job["output"]
            _write_json(output / "runtime.json", state)
        heartbeat()
        event = _run_worker(job, min(deadline, time.monotonic() + args.case_timeout), args.max_rss_gb,
                            output / "workers.log", heartbeat=heartbeat)
        if event["status"] == "TIME_BUDGET_EXHAUSTED" and time.monotonic() < deadline:
            event["status"] = "CASE_TIMEOUT"
            _write_json(Path(job["output"]) / "worker.json", event)
        state.pop("active_worker", None)
        state["workers"].append(event)
        checkpoint()
        return event

    try:
        validation = output / "preflight/validation.json"
        if not validation.exists() or json.loads(validation.read_text())["status"] != "PASS":
            print("Validating predictor precision, count-only/native agreement, coherent phases and cleanup...", flush=True)
            event = launch(dict(preflight=True, output=str(output / "preflight"), epsilon=args.epsilon))
            if event["status"] != "COMPLETE":
                checkpoint("PREFLIGHT_INCOMPLETE")
                print(f"Preflight incomplete. Inspect {output / 'workers.log'}", flush=True)
                return 1
        if args.preflight_only:
            checkpoint("PREFLIGHT_COMPLETE")
            print(f"PASS: {validation}")
            return 0
        for dataset in args.datasets:
            path = (args.books if dataset == "books" else args.facebook).resolve()
            name = "books_200M_uint32" if dataset == "books" else "fb_200M_uint64"
            if time.monotonic() >= deadline:
                checkpoint("TIME_BUDGET_EXHAUSTED")
                return 0
            print(f"Verifying official SOSD checksum: {name}", flush=True)
            source = verify_source(path, name)
            saved = manifest["sources"].get(dataset)
            if saved and saved["source"] != dict(source):
                raise ValueError("Resume source content differs from the recorded verified dataset")
            manifest["sources"][dataset] = dict(source=dict(source), path=str(path), identity=_file_identity(path))
            for replicate in (0, 1) if args.confirm_subset else (0,):
                pool_path = output / f"{dataset}_ordinals_{replicate}.npy"
                if not pool_path.exists():
                    temporary = pool_path.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, nested_ordinals(source["source_records"], args.max_size, args.sample_seed + replicate))
                    temporary.replace(pool_path)
                ordinal_hash = hashlib.sha256(pool_path.read_bytes()).hexdigest()
                key = f"ordinals_{replicate}_sha256"
                if saved and key in saved and saved[key] != ordinal_hash:
                    raise ValueError("Nested source ordinal pool changed")
                manifest["sources"][dataset][key] = ordinal_hash
            _write_json(output / "manifest.json", manifest)
            checkpoint()
        sizes = planned_sizes(settings)
        interrupted = False
        for size in sizes:
            for dataset in args.datasets:
                source = manifest["sources"][dataset]
                for fanout in settings["fanouts"]:
                    series = f"{dataset}/{fanout}"
                    if series in state.get("resource_stopped_series", {}):
                        state["skipped"].append(dict(dataset=dataset, fanout=fanout, n=size,
                            reason=state["resource_stopped_series"][series]))
                        continue
                    ratios, findings = summarize(output, args.minimum_improvement)
                    cross = [row for row in findings if row["dataset"] == dataset and row["fanout"] == fanout
                             and row["replicate"] == 0 and row["metric"] == "native_gates" and row["crossover"]]
                    if args.sizes is None and len({row["operation"] for row in cross}) == 2:
                        if series not in state["stopped_series"]:
                            state["stopped_series"].append(series)
                        state["skipped"].append(dict(dataset=dataset, fanout=fanout, n=size,
                                                     reason="BOTH_QUERY_GATE_CROSSOVERS_CONFIRMED"))
                        continue
                    for architecture in ("separator", "learned"):
                        folder = output / "cases" / dataset / f"subset_0" / f"fanout_{fanout}" / str(size) / architecture
                        complete = completed_operations(folder, args.retry_incomplete)
                        if len(complete) == 2:
                            continue
                        prior = [event for event in state["workers"] if event["output"] == str(folder.relative_to(output)) and event["status"] != "COMPLETE"]
                        if prior and not args.retry_incomplete:
                            state["skipped"].append(dict(dataset=dataset, fanout=fanout, n=size, architecture=architecture,
                                                         reason="PREVIOUS_INCOMPLETE_WORKER_USE_RETRY_INCOMPLETE"))
                            continue
                        if time.monotonic() >= deadline:
                            interrupted = True
                            break
                        job = dict(settings, dataset=dataset, source=source["source"], path=source["path"],
                                   source_identity=source["identity"], n=size, fanout=fanout,
                                   architecture=architecture, replicate=0, output=str(folder),
                                   ordinals=str(output / f"{dataset}_ordinals_0.npy"), completed_operations=complete)
                        print(f"Counting {dataset}, N={size:,}, fanout={fanout}, {architecture}...", flush=True)
                        event = launch(job)
                        if event["status"] in ("CASE_TIMEOUT", "RSS_LIMIT_EXCEEDED"):
                            state.setdefault("resource_stopped_series", {})[series] = event["status"]
                        for operation in ("point", "range"):
                            row_path = folder / f"{operation}.json"
                            if row_path.exists():
                                result = json.loads(row_path.read_text())
                                if result["status"] == "COUNTED_OVER_RESOURCE_LIMIT":
                                    state.setdefault("resource_stopped_series", {})[series] = result["cap_reason"]
                        if event["status"] == "INTERRUPTED":
                            interrupted = True
                            break
                    if interrupted:
                        break
                if interrupted:
                    break
            if interrupted:
                break
        if args.confirm_subset and not interrupted and time.monotonic() < deadline:
            _, findings = summarize(output, args.minimum_improvement)
            requests = sorted({(row["dataset"], row["fanout"], n)
                               for row in findings if row["metric"] == "native_gates" and row["replicate"] == 0 and row["crossover"]
                               for n in (row["crossover"]["observed_at"], row["crossover"]["confirmed_at"])})
            for dataset, fanout, size in requests:
                source = manifest["sources"][dataset]
                for architecture in ("separator", "learned"):
                    if time.monotonic() >= deadline:
                        break
                    folder = output / "cases" / dataset / "subset_1" / f"fanout_{fanout}" / str(size) / architecture
                    complete = completed_operations(folder, args.retry_incomplete)
                    if len(complete) == 2:
                        continue
                    event = launch(dict(settings, dataset=dataset, source=source["source"], path=source["path"],
                                        source_identity=source["identity"], n=size, fanout=fanout,
                                        architecture=architecture, replicate=1, output=str(folder),
                                        ordinals=str(output / f"{dataset}_ordinals_1.npy"), completed_operations=complete))
                    if event["status"] == "INTERRUPTED":
                        interrupted = True
                        break
                if interrupted:
                    break
        if source_hashes() != hashes:
            raise ValueError("Benchmark sources changed before finalization")
        checkpoint("TIME_BUDGET_EXHAUSTED" if time.monotonic() >= deadline else "INTERRUPTED" if interrupted
                   else "SCAN_COMPLETE_WITH_RESOURCE_STOPS" if state.get("resource_stopped_series") else "SCAN_COMPLETE")
    except KeyboardInterrupt:
        checkpoint("INTERRUPTED")
    except Exception:
        checkpoint("FAILED")
        raise
    print(f"Saved raw results, ratios, thresholds and plots: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
