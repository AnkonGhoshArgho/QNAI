import argparse
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

import numpy as np

from qnli_v3.datasets import verify_source
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import LayoutSpec, Records, build_snapshot
from qnli_v3.model import Snapshot
from qnli_v3.planner import _write_json

from .adaptive_build import select_snapshot
from .crossover import (MEMORY, ROOT, _file_identity, canonical, fingerprint, make_workload,
                        nested_ordinals, preflight, source_hashes, validate_classical, validate_widths)
from .counting import count_resources, counting_backend
from .layout_search import _map
from .profile_cache import ProfileCache, circuit_runtime
from dataclasses import replace
from .resource_bounds import ResourceModel, validate_actual


ARMS = ("separator", "diverse", "provable", "adaptive-separator")


def _read_checked(path):
    value = json.loads(Path(path).read_text())
    checksum = value.pop("checksum", None)
    if checksum != fingerprint(value):
        raise ValueError("Study artifact checksum mismatch: " + str(path))
    return value


def _save_checked(path, value):
    encoded = dict(value, checksum=fingerprint(value))
    _write_json(path, encoded)


def _rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else 1024 * value)


def check_source_identity(path, verified_identity):
    if tuple(_file_identity(path)) != tuple(verified_identity):
        raise ValueError("Verified source changed while sampling")


def fixed_topology_control(snapshot, workload, cache_path):
    root = _map(snapshot.layout.root, lambda node, depth: replace(node, learned=False, precision=None))
    control = build_snapshot(snapshot.records, config=snapshot.config,
        layout=LayoutSpec(root, name="post_selection_fixed_topology_model_removal"))
    structure = lambda tree: [(node.span, node.owned, node.prefix, tuple(c.span for c in node.children))
                               for node in sorted(tree.nodes, key=lambda node: node.prefix)]
    if structure(control) != structure(snapshot) or control.path_widths != snapshot.path_widths:
        raise AssertionError("Model-removal control changed topology or ownership")
    validate_classical(control, workload, compact=True)
    epsilon = snapshot.config.epsilon
    cache = ProfileCache(cache_path, hashes=source_hashes(), records_id=snapshot.records.fingerprint,
        workload_id=workload["fingerprint"], memory=MEMORY, epsilon=epsilon)
    operations = {}
    for name, build in (("point", build_point), ("range", build_range)):
        profile = cache.load(control, name)
        if profile is None:
            with counting_backend():
                query = build(control, **MEMORY)
            allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", epsilon)
            metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
            profile = dict(metrics=metrics, query_metadata=query.metadata,
                arithmetic=validate_widths(control, query.metadata["rank"]["stages"]),
                memory_events=getattr(query.emitter, "memory_events", []),
                cache_source="post_selection_control")
            cache.save(control, name, profile)
        operations[name] = profile["metrics"]
    return dict(role="POST_SELECTION_CONTROL_OUTSIDE_SEARCH_BUDGET", topology_preserved=True,
        learned_nodes=0, height=control.height, path_bits=control.path_bits,
        objective_native_gates=sum(row["native_gates"] for row in operations.values()),
        peak_qubits=max(row["peak_qubits"] for row in operations.values()),
        operations=operations, profile_cache_hits=cache.hits)


def worker(job_path):
    job = _read_checked(job_path)
    output = Path(job["output"])
    if source_hashes() != job["source_hashes"] or circuit_runtime() != job["runtime"]:
        raise ValueError("Worker sources/runtime disagree with frozen study")
    parent_pid = os.getppid()
    progress_state = {}
    def monitor():
        while True:
            if os.getppid() != parent_pid:
                os._exit(88)
            _write_json(output / "heartbeat.json", dict(peak_rss_bytes=_rss(), progress=progress_state))
            time.sleep(0.25)
    threading.Thread(target=monitor, daemon=True).start()
    if job.get("native_preflight"):
        result = preflight(output / "native_validation", job["epsilon"])
        _save_checked(output / "result.json", dict(status="COMPLETE", preflight=result["status"],
            source_hashes=job["source_hashes"], runtime=job["runtime"]))
        return
    raw = Path(job["records_file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != job["records_sha256"]:
        raise ValueError("Sample file changed")
    records = Records.from_dict(json.loads(raw))
    if records.fingerprint != job["records_fingerprint"]:
        raise ValueError("Sample record identity changed")
    workload = make_workload(records, job["query_count"], job["query_seed"])
    if workload["fingerprint"] != job["workload_fingerprint"]:
        raise ValueError("Query workload changed")
    trajectory = []
    started = time.perf_counter()
    def progress(details):
        nonlocal progress_state
        if source_hashes() != job["source_hashes"]:
            raise ValueError("Sources changed during selection")
        progress_state = dict(details, elapsed_seconds=time.perf_counter() - started)
        _write_json(output / "progress.json", progress_state)
        if details["stage"] == "candidate_complete":
            trajectory.append(dict(elapsed_seconds=progress_state["elapsed_seconds"],
                identity=details["layout"], gates=details["objective_native_gates"]))
    arm = job["arm"]
    parent = None
    if job.get("initial_parent"):
        parent_path = Path(job["initial_parent"])
        if hashlib.sha256(parent_path.read_bytes()).hexdigest() != job["initial_parent_sha256"]:
            raise ValueError("Frozen attribution parent changed")
        parent = Snapshot.load(parent_path)
    snapshot, selection = select_snapshot(records, fanout=job["fanout"], leaf_capacity=job["leaf_capacity"],
        precision=0, epsilon=job["epsilon"], candidate_limit=job.get("effective_budget", 1 if arm == "separator" else job["candidate_budget"]),
        model_fit_limit=job["model_fit_limit"], refinement_steps=job.get("steps", job["refinement_steps"]),
        max_qubits=job["max_qubits"], max_native_gates=job["max_native_gates"], workload=workload,
        checkpoint_dir=output / "checkpoints", progress=progress,
        search_policy=job.get("search_policy", "provable" if arm in ("provable", "adaptive-separator") else "diverse"),
        cost_cache_dir=Path(job.get("circuit_cache_dir", Path(job["study_output"]) / "circuit_cache")),
        proposal_limit=job["proposal_limit"], bound_analysis_limit=job["bound_analysis_limit"],
        lookahead=job["lookahead"], learned_allowed=job.get("learned_allowed", arm != "adaptive-separator"),
        fitter_mode=job.get("fitter", "bucket"), fixed_topology=job.get("fixed_topology", False),
        separator_budget=job.get("separator_budget"), cap_aware=job.get("cap_aware", True), initial_snapshot=parent)
    selection_seconds = time.perf_counter() - started
    profiles = selection.pop("selected_profiles")
    selected = next(row for row in selection["candidates"]
                    if row["canonical_layout_identifier"] == selection["selected_layout"])
    actual = {"operations": {name: profile["metrics"] for name, profile in profiles.items()}}
    post_model = ResourceModel(records, epsilon=job["epsilon"])
    bound = post_model.analyze(snapshot)
    validate_actual(bound, actual)
    operations = {}
    for name, profile in profiles.items():
        metrics = dict(profile["metrics"])
        parts = dict(bound["operations"][name]["components"])
        if "qrom" in parts:
            parts["record_qrom"] = parts.pop("qrom")
        if "correction_and_rank" in parts:
            parts["correction_and_routing"] = parts.pop("correction_and_rank")
        assert sum(parts.values()) == metrics["native_gates"]
        metrics["disjoint_component_native_gates"] = parts
        metrics["range_state_error_bound"] = (profile["query_metadata"].get("preparation", {}).get(
            "logical_state_error_bound", 0) + metrics["synthesis_operator_error_bound"])
        operations[name] = metrics
    row = dict(status="COMPLETE", arm=arm, dataset=job["dataset"], records=records.n,
        study_kind=job.get("study_kind", "provable"), qubit_cap=job["max_qubits"],
        cap_mode=job.get("cap_mode", "wide"), repetition=job.get("repetition", 0),
        independent_cold_cache=job.get("independent_cold_cache", False),
        parent_construction=job.get("parent_construction"), steps=job.get("steps", job["refinement_steps"]),
        fitter=job.get("fitter", "bucket"),
        evidence_scope=job["evidence_scope"], fanout=job["fanout"], leaf_capacity=job["leaf_capacity"],
        candidate_budget=job.get("effective_budget", job["candidate_budget"]), effective_evaluations=len(selection["candidates"]),
        source=job["source"], records_fingerprint=records.fingerprint, workload_fingerprint=workload["fingerprint"],
        sample_seed=job["sample_seed"], query_seed=job["query_seed"], query_count=job["query_count"],
        key_width=records.key_width, payload_width=records.payload_width, epsilon=job["epsilon"],
        height=snapshot.height, path_bits=snapshot.path_bits, learned_nodes=selected["learned_nodes"],
        selected_layout=selection["selected_layout"], selected_source=selected["source"],
        objective_native_gates=selected["objective_native_gates"], peak_qubits=selected["peak_qubits"],
        selected_is_separator=selection["selected_is_separator"], operations=operations,
        source_hashes=job["source_hashes"], runtime=job["runtime"], selection_seconds=selection_seconds,
        worker_seconds=time.perf_counter() - started, construction_trajectory=trajectory,
        snapshot_serialized_bytes=len(canonical(snapshot.to_dict())), classical_catalog_union_bytes=None,
        exact_depth="NOT_COMPUTED", hardware_throughput=None, hardware_execution=False,
        quantum_simulation_of_large_resource_circuit=False, shared_profile_cache_hits=selection["circuit_cache_hits"],
        selection=selection, selected_stage_ledgers=bound["stages"],
        post_selection_prediction_scope="Audit only; not counted as pre-evaluation prediction for comparator arms")
    if selected["learned_nodes"]:
        row["fixed_topology_model_removal"] = fixed_topology_control(snapshot, workload,
            Path(job["study_output"]) / "circuit_cache")
    else:
        row["fixed_topology_model_removal"] = None
    snapshot.save(output / "selected_snapshot.json")
    row["worker_seconds"] = time.perf_counter() - started
    row["worker_peak_rss_bytes"] = _rss()
    row["persisted_bytes_before_result"] = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    _save_checked(output / "result.json", row)
    print(json.dumps(dict(dataset=row["dataset"], records=records.n, fanout=row["fanout"],
        arm=arm, gates=row["objective_native_gates"], qubits=row["peak_qubits"],
        evaluations=row["effective_evaluations"], seconds=selection_seconds)), flush=True)


def summarize(output):
    output = Path(output)
    reports = [_read_checked(path) for path in sorted((output / "cases").glob("*/*/*/result.json"))]
    groups = {}
    for report in reports:
        key = report["dataset"], report["records"], report["fanout"], report["evidence_scope"]
        groups.setdefault(key, {})[report["arm"]] = report
    rows, comparisons = [], []
    for key, arms in sorted(groups.items()):
        if "separator" not in arms:
            continue
        separator = arms["separator"]
        complete = all(name in arms for name in ARMS)
        diverse = arms.get("diverse")
        for arm, report in arms.items():
            search = report["selection"]["search"]
            proofs = [row for row in search["proposals"] if "resource_certificate" in row]
            tested = [row for row in proofs if row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"]
            positive = [row for row in proofs if row["resource_certificate"]["status"] == "PROVEN_GATE_IMPROVEMENT"]
            row = dict(dataset=key[0], records=key[1], fanout=key[2], evidence_scope=key[3],
                arm=arm, matched_group_complete=complete, gates=report["objective_native_gates"],
                peak_qubits=report["peak_qubits"], gate_ratio_to_separator=report["objective_native_gates"] /
                    separator["objective_native_gates"], qubit_ratio_to_separator=report["peak_qubits"] / separator["peak_qubits"],
                gate_ratio_to_diverse=None if diverse is None else report["objective_native_gates"] / diverse["objective_native_gates"],
                qubit_ratio_to_diverse=None if diverse is None else report["peak_qubits"] / diverse["peak_qubits"],
                height=report["height"], learned_nodes=report["learned_nodes"],
                candidate_budget=report["candidate_budget"], effective_evaluations=report["effective_evaluations"],
                model_fits=search.get("model_fit_evaluations"), proposals=search.get("proposal_count"),
                bound_analyses=search.get("resource_model", {}).get("analyses"),
                sound_checked_predictions=search.get("bound_validations", 0),
                false_certifications=search.get("false_certifications", 0),
                certified_parent_improvements=len(positive),
                certified_improvements_fully_evaluated=sum(x["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED" for x in positive),
                preanalyzed_but_not_fully_evaluated=len(proofs) - len(tested),
                bound_analysis_seconds=search.get("resource_model", {}).get("analysis_seconds"),
                selection_seconds=report["selection_seconds"], profile_cache_hits=report["shared_profile_cache_hits"],
                bound_peak_qubits="UNKNOWN_REQUIRES_FULL_EVALUATOR")
            rows.append(row)
        pareto = [arm for arm, r in arms.items() if not any(
            s["objective_native_gates"] <= r["objective_native_gates"] and s["peak_qubits"] <= r["peak_qubits"]
            and (s["objective_native_gates"] < r["objective_native_gates"] or s["peak_qubits"] < r["peak_qubits"])
            for other, s in arms.items() if other != arm)]
        capped = {}
        for arm, report in arms.items():
            feasible = [r for r in report["selection"]["candidates"]
                        if r["status"] == "FEASIBLE" and r["peak_qubits"] <= separator["peak_qubits"]]
            best = min(feasible, key=lambda r: (r["objective_native_gates"], r["peak_qubits"],
                                               r["canonical_layout_identifier"]), default=None)
            capped[arm] = None if best is None else dict(gates=best["objective_native_gates"],
                qubits=best["peak_qubits"], learned_nodes=best["learned_nodes"])
        time_check = None
        if diverse is not None and "provable" in arms:
            horizon = min(diverse["selection_seconds"], arms["provable"]["selection_seconds"])
            choices = {}
            for arm in ("diverse", "provable"):
                report = arms[arm]
                by_id = {r["canonical_layout_identifier"]: r for r in report["selection"]["candidates"]}
                feasible = [by_id[e["identity"]] for e in report["construction_trajectory"]
                            if e["elapsed_seconds"] <= horizon and by_id[e["identity"]]["status"] == "FEASIBLE"]
                choices[arm] = min((r["objective_native_gates"] for r in feasible), default=None)
            time_check = dict(seconds=horizon, best_completed_gate_objectives=choices,
                scope="Exploratory single-run prefix, shared-cache order confounded; not a controlled speed claim")
        comparisons.append(dict(dataset=key[0], records=key[1], fanout=key[2], evidence_scope=key[3],
            matched_group_complete=complete, pareto_selected_arms=pareto,
            equal_qubit_cap=separator["peak_qubits"], best_evaluated_at_equal_cap=capped,
            equal_cap_scope="Post-hoc filter of evaluated catalogs, not a new cap-optimized search",
            equal_construction_time_prefix=time_check))
    if rows:
        with (output / "ratios.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _save_checked(output / "summary.json", dict(rows=rows, comparisons=comparisons,
        complete_group_count=sum(g["matched_group_complete"] for g in comparisons),
        interpretation="Compare complete matched groups only; native counts are not hardware timings."))
    return rows


def _launch(job, deadline, timeout, rss_gb):
    folder = Path(job["output"])
    folder.mkdir(parents=True, exist_ok=True)
    _save_checked(folder / "job.json", job)
    started = time.monotonic()
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    reason = None
    with (folder / "worker.log").open("a") as log:
        process = subprocess.Popen([sys.executable, "-m", "qnai.provable_study", "--worker",
                                    str(folder / "job.json")], stdout=log, stderr=log, env=env)
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    reason = "TIME_BUDGET_EXHAUSTED"
                    break
                if time.monotonic() - started >= timeout:
                    reason = "CASE_TIMEOUT"
                    break
                heartbeat = folder / "heartbeat.json"
                if rss_gb and heartbeat.exists():
                    try:
                        rss = json.loads(heartbeat.read_text())["peak_rss_bytes"]
                    except (ValueError, KeyError):
                        rss = 0
                    if rss > rss_gb * 1024 ** 3:
                        reason = "RSS_LIMIT_EXCEEDED"
                        break
                time.sleep(0.25)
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
        exit_code=process.returncode, elapsed_seconds=time.monotonic() - started)
    _save_checked(folder / "worker_status.json", event)
    return event


def _sample(records, path, source, name, output, sample_seed, count):
    if records is None:
        ordinals = np.sort(nested_ordinals(source["source_records"], count, sample_seed))
        raw = np.memmap(path, dtype=f"<u{source['native_key_width']//8}", offset=8, mode="r",
                        shape=(source["source_records"],))
        records = Records(tuple(map(int, raw[ordinals])), tuple(map(int, ordinals)),
                          source["native_key_width"], 32)
        del raw
    folder = output / "samples" / name / str(records.n)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "records.json"
    content = canonical(records.to_dict())
    if destination.exists() and destination.read_bytes() != content:
        raise ValueError("Existing sample differs from deterministic source")
    destination.write_bytes(content)
    return records, destination, hashlib.sha256(content).hexdigest()


def _main(argv=None, session=None):
    parser = argparse.ArgumentParser(prog="qnai provable-study")
    parser.add_argument("--datasets", nargs="+", choices=("books", "facebook"), default=["books", "facebook"])
    parser.add_argument("--cases", nargs="+", default=["1000:16", "4000:16", "4000:128"], metavar="RECORDS:FANOUT")
    parser.add_argument("--candidate-budget", type=int, default=16)
    parser.add_argument("--proposal-limit", type=int)
    parser.add_argument("--bound-analysis-limit", type=int)
    parser.add_argument("--lookahead", type=int)
    parser.add_argument("--model-fit-limit", type=int, default=1000000)
    parser.add_argument("--refinement-steps", type=int, default=1)
    parser.add_argument("--leaf-capacity", type=int, default=16)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--query-seed", type=int, default=43)
    parser.add_argument("--query-count", type=int, default=64)
    parser.add_argument("--epsilon", type=float, default=1e-10)
    parser.add_argument("--max-qubits", type=int, default=100000)
    parser.add_argument("--max-native-gates", type=int, default=0)
    parser.add_argument("--time-budget", type=float, default=1800)
    parser.add_argument("--case-timeout", type=float, default=240)
    parser.add_argument("--max-rss-gb", type=float, default=4)
    parser.add_argument("--books", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/books_200M_uint32")
    parser.add_argument("--facebook", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/fb_200M_uint64")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        try:
            worker(args.worker)
        except Exception as error:
            job = _read_checked(args.worker)
            _save_checked(Path(job["output"]) / "failure.json", dict(status="FAILED",
                error_type=type(error).__name__, reason=str(error), source_hashes=job["source_hashes"]))
            raise
        return 0
    if args.summarize:
        summarize(args.summarize)
        return 0
    if (args.output is None) == (args.resume is None):
        parser.error("Specify exactly one of --output or --resume")
    try:
        cases = [tuple(map(int, item.split(":"))) for item in args.cases]
        if any(len(item) != 2 or item[0] < 1 or item[1] < 2 for item in cases):
            raise ValueError()
    except ValueError:
        parser.error("Cases must be positive RECORDS:FANOUT pairs with fanout at least two")
    args.proposal_limit = max(16, 8 * args.candidate_budget) if args.proposal_limit is None else args.proposal_limit
    args.bound_analysis_limit = args.proposal_limit if args.bound_analysis_limit is None else args.bound_analysis_limit
    if min(args.candidate_budget, args.proposal_limit, args.model_fit_limit, args.leaf_capacity,
           args.query_count, args.max_qubits) < 1 or args.bound_analysis_limit < 0 or min(
           args.time_budget, args.case_timeout, args.max_rss_gb) <= 0:
        parser.error("Budgets and capacities must be positive")
    if (not math.isfinite(args.epsilon) or not 0 < args.epsilon < 1
            or min(args.sample_seed, args.query_seed, args.refinement_steps) < 0
            or (args.lookahead is not None and args.lookahead < 1)
            or not all(math.isfinite(x) for x in (args.time_budget, args.case_timeout, args.max_rss_gb))
            or len(set(cases)) != len(cases)):
        parser.error("Invalid accuracy, seeds, work limits, or repeated case")
    output = (args.output or args.resume).resolve()
    if args.output and output.exists() and any(output.iterdir()):
        parser.error("New output must be empty; use --resume")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".study.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items()
                if key not in ("output", "resume", "summarize", "worker", "time_budget")}
    identity = dict(settings=settings, source_hashes=source_hashes(), runtime=circuit_runtime())
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        prior = _read_checked(manifest_path)
        if prior["identity"] != identity:
            raise ValueError("Resume requires unchanged scientific settings, sources and runtime")
        old_runtime = _read_checked(output / "runtime.json")
        elapsed = old_runtime["elapsed_seconds"]
        events = list(old_runtime["workers"])
    else:
        if args.resume:
            raise ValueError("No existing study manifest to resume")
        _save_checked(manifest_path, dict(identity=identity, created_utc=datetime.now(timezone.utc).isoformat(),
            base_sha="bfadd9772b3b33bcfec7fd4a24ad0d05f9ea527e",
            implementation_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            interpretation="Time and memory guarded symbolic resource study; no hardware throughput"))
        elapsed = 0.0
        events = []
    started = time.monotonic()
    deadline = started + max(0, args.time_budget - elapsed)
    def checkpoint(status):
        _save_checked(output / "runtime.json", dict(status=status, elapsed_seconds=elapsed + time.monotonic()-started,
            time_budget=args.time_budget, workers=events))
        summarize(output)
    if session is not None:
        session.update(checkpoint=checkpoint, output=output)
    checkpoint("RUNNING")
    if time.monotonic() >= deadline:
        checkpoint("TIME_BUDGET_EXHAUSTED")
        return 0
    common = dict(study_output=str(output), source_hashes=identity["source_hashes"], runtime=identity["runtime"],
        **{key: value for key, value in settings.items() if key not in ("books", "facebook", "datasets", "cases")})
    native_output = output / "preflight"
    if not (native_output / "result.json").exists():
        event = _launch(dict(common, output=str(native_output), native_preflight=True),
                        deadline, args.case_timeout, args.max_rss_gb)
        events.append(dict(case="native_coherent_preflight", **event))
        if event["status"] != "COMPLETE":
            checkpoint("PREFLIGHT_INCOMPLETE")
            return 1
    else:
        native_check = _read_checked(native_output / "result.json")
        if native_check["preflight"] != "PASS" or native_check["source_hashes"] != identity["source_hashes"]:
            raise ValueError("Native preflight identity or validation changed")
    sources = {}
    source_identities = {}
    packaged_inputs = {}
    for dataset in args.datasets:
        path = getattr(args, dataset).resolve()
        name = "books_200M_uint32" if dataset == "books" else "fb_200M_uint64"
        if path.exists():
            verified = verify_source(path, name)
            sources[dataset] = dict(verified)
            source_identities[dataset] = verified.identity
        else:
            sources[dataset] = None
        packaged_path = ROOT / "results/real_release" / (name + "_8") / "records.json"
        provenance_path = packaged_path.with_name("provenance.json")
        packaged = Records.from_dict(json.loads(packaged_path.read_text()))
        released = json.loads(provenance_path.read_text())
        if not released.get("checksum_verified") or released["native_key_width"] != packaged.key_width:
            raise ValueError("Packaged real-data provenance invalid")
        tracked = subprocess.run(["git", "show", "HEAD:" + str(packaged_path.relative_to(ROOT))],
                                 cwd=ROOT, capture_output=True, check=True).stdout
        if tracked != packaged_path.read_bytes():
            raise ValueError("Packaged sample differs from its versioned released artifact")
        if sources[dataset] is not None:
            raw = np.memmap(path, dtype=f"<u{packaged.key_width//8}", offset=8, mode="r",
                            shape=(sources[dataset]["source_records"],))
            if tuple(map(int, raw[list(packaged.payloads)])) != packaged.keys:
                raise ValueError("Packaged records do not match verified original source ordinals")
            del raw
        packaged_inputs[dataset] = (packaged, released, packaged_path)
    for count, fanout, scope in [(8, cases[0][1], "packaged_real_preflight"),
                                *((n, f, "real_nested_pilot") for n, f in cases)]:
        for dataset in args.datasets:
            path = getattr(args, dataset).resolve()
            packaged, released, packaged_path = packaged_inputs[dataset]
            if scope == "real_nested_pilot" and sources[dataset] is None:
                _save_checked(output / f"{dataset}_{count}_{fanout}_unavailable.json",
                    dict(status="NOT_RUN_SOURCE_UNAVAILABLE", dataset=dataset, records=count, fanout=fanout))
                continue
            if sources[dataset] is not None:
                check_source_identity(path, source_identities[dataset])
            sample, records_path, sample_hash = _sample(packaged if scope == "packaged_real_preflight" else None,
                path, sources[dataset], dataset + "_" + scope, output, args.sample_seed, count)
            if sources[dataset] is not None:
                check_source_identity(path, source_identities[dataset])
            workload = make_workload(sample, args.query_count, args.query_seed)
            source = sources[dataset] or dict(released, packaged_records_sha256=hashlib.sha256(packaged_path.read_bytes()).hexdigest())
            for arm in ARMS:
                folder = output / "cases" / f"{dataset}_{scope}" / f"{count}_{fanout}" / arm
                if (folder / "result.json").exists():
                    completed = _read_checked(folder / "result.json")
                    if completed["source_hashes"] != identity["source_hashes"]:
                        raise ValueError("Completed case sources changed")
                    continue
                if time.monotonic() >= deadline:
                    checkpoint("TIME_BUDGET_EXHAUSTED")
                    return 0
                if source_hashes() != identity["source_hashes"]:
                    raise ValueError("Sources changed during the frozen study")
                print(f"START {dataset} N={count} fanout={fanout} arm={arm}", flush=True)
                job = dict(common, output=str(folder), dataset=dataset, source=source,
                    fanout=fanout, arm=arm, evidence_scope=scope, records_file=str(records_path),
                    records_sha256=sample_hash, records_fingerprint=sample.fingerprint,
                    workload_fingerprint=workload["fingerprint"])
                if scope == "packaged_real_preflight":
                    job["candidate_budget"] = min(4, args.candidate_budget)
                event = _launch(job, deadline, args.case_timeout, args.max_rss_gb)
                events.append(dict(dataset=dataset, records=count, fanout=fanout, arm=arm, **event))
                checkpoint("RUNNING")
                if event["status"] == "INTERRUPTED":
                    checkpoint("INTERRUPTED")
                    return 130
                if event["status"] != "COMPLETE" and scope == "packaged_real_preflight":
                    checkpoint("PACKAGED_PREFLIGHT_INCOMPLETE")
                    return 1
    checkpoint("COMPLETE" if all(event["status"] == "COMPLETE" for event in events)
               else "COMPLETE_WITH_INCOMPLETE_CASES")
    return 0


def main(argv=None):
    session = {}
    try:
        return _main(argv, session)
    except BaseException as error:
        if session:
            status = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            _save_checked(session["output"] / "study_failure.json", dict(status=status,
                error_type=type(error).__name__, reason=str(error)))
            try:
                session["checkpoint"](status)
            except Exception as checkpoint_error:
                print("Failure checkpoint could not summarize: " + str(checkpoint_error), file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
