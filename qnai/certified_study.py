import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import numpy as np

from qnli_v3.datasets import verify_source
from qnli_v3.model import Records

from . import provable_study as base
from .crossover import ROOT, make_workload, source_hashes
from .profile_cache import circuit_runtime


PRIMARY = ("separator", "diverse", "provable", "adaptive-exact", "insertion", "exact-post-parent", "certified-learned")


def completed_case(path):
    path = Path(path)
    status = path.with_name("worker_status.json")
    if not path.exists() or not status.exists() or base._read_checked(status)["status"] != "COMPLETE":
        return None
    return base._read_checked(path)


def arm_settings(arm, budget, post_budget, steps):
    settings = dict(effective_budget=budget, steps=steps, learned_allowed=True,
                    search_policy="certified-learned", fitter="bucket", cap_aware=True)
    if arm == "separator":
        settings.update(effective_budget=1, steps=1, search_policy="diverse")
    elif arm == "diverse":
        settings.update(steps=1, search_policy="diverse")
    elif arm == "provable":
        settings.update(steps=1, search_policy="provable")
    elif arm == "adaptive-exact":
        settings["learned_allowed"] = False
    elif arm in ("insertion", "exact-post-parent"):
        settings.update(effective_budget=post_budget, separator_budget=1,
                        learned_allowed=arm == "insertion", fixed_topology=arm == "insertion")
    elif arm == "one-step":
        settings["steps"] = 1
    elif arm == "regression":
        settings["fitter"] = "regression"
    elif arm == "gate-only":
        settings["cap_aware"] = False
    elif arm != "certified-learned":
        raise ValueError("Unknown certified-study arm")
    return settings


def summarize(output):
    output = Path(output)
    reports = [report for p in sorted((output / "cases").glob("*/*/*/*/*/result.json"))
               if (report := completed_case(p)) is not None]
    groups = {}
    for report in reports:
        key = report["dataset"], report["records"], report["fanout"], report["cap_mode"], report["repetition"], report["evidence_scope"]
        groups.setdefault(key, {})[report["arm"]] = report
    rows = []
    for key, arms in sorted(groups.items()):
        for arm, report in sorted(arms.items()):
            search = report["selection"]["search"]
            row = dict(dataset=key[0], records=key[1], fanout=key[2], cap_mode=key[3], repetition=key[4],
                evidence_scope=key[5], arm=arm, gates=report["objective_native_gates"],
                peak_qubits=report["peak_qubits"], qubit_cap=report["qubit_cap"],
                learned_nodes=report["learned_nodes"], height=report["height"],
                effective_evaluations=report["effective_evaluations"], candidate_budget=report["candidate_budget"],
                proposals=search.get("proposal_count"), fit_units=search.get("model_fit_evaluations"),
                bound_analyses=search.get("resource_model", {}).get("analyses"),
                checked_bounds=search.get("bound_validations", 0), false_bounds=search.get("false_certifications", 0),
                best_analyzed_learned=search.get("best_analyzed_learned"),
                best_feasible_evaluated_learned=search.get("best_feasible_evaluated_learned"),
                selection_seconds=report["selection_seconds"], worker_seconds=report["worker_seconds"],
                peak_rss_bytes=report["worker_peak_rss_bytes"],
                isolated_cold_cache=report["independent_cold_cache"],
                complete_primary_group=all(name in arms for name in PRIMARY) if key[3] == "wide" and key[4] == 0 else None)
            for name in ("separator", "diverse", "provable", "adaptive-exact", "exact-post-parent"):
                reference = arms.get(name)
                if reference is None and key[3] != "wide":
                    reference = groups.get((key[0], key[1], key[2], "wide", 0, key[5]), {}).get(name) if name == "separator" else None
                row["gate_ratio_to_" + name] = None if reference is None else report["objective_native_gates"] / reference["objective_native_gates"]
                row["qubit_ratio_to_" + name] = None if reference is None else report["peak_qubits"] / reference["peak_qubits"]
            rows.append(row)
    if rows:
        with (output / "ratios.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()} for row in rows)
    base._save_checked(output / "summary.json", dict(rows=rows,
        interpretation="Only complete matched groups support comparisons. Isolated cold per-arm caches. No hardware timing."))
    return rows


def _parser():
    parser = argparse.ArgumentParser(prog="qnai certified-study")
    parser.add_argument("--datasets", nargs="+", choices=("books", "facebook"), default=["books", "facebook"])
    parser.add_argument("--cases", nargs="+", default=["1000:16", "4000:128", "10000:128", "100000:128"])
    parser.add_argument("--ablation-cases", nargs="*", default=["1000:16"])
    parser.add_argument("--cap-cases", nargs="*", default=["1000:16"])
    parser.add_argument("--candidate-budget", type=int, default=16)
    parser.add_argument("--post-parent-budget", type=int, default=8)
    parser.add_argument("--proposal-limit", type=int, default=128)
    parser.add_argument("--bound-analysis-limit", type=int, default=128)
    parser.add_argument("--model-fit-limit", type=int, default=1000000)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--query-count", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--query-seed", type=int, default=43)
    parser.add_argument("--leaf-capacity", type=int, default=16)
    parser.add_argument("--epsilon", type=float, default=1e-10)
    parser.add_argument("--max-qubits", type=int, default=100000)
    parser.add_argument("--max-native-gates", type=int, default=0)
    parser.add_argument("--time-budget", type=float, default=1800)
    parser.add_argument("--case-timeout", type=float, default=120)
    parser.add_argument("--max-rss-gb", type=float, default=4)
    parser.add_argument("--timing-repetitions", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--books", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/books_200M_uint32")
    parser.add_argument("--facebook", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/fb_200M_uint64")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--summarize", type=Path)
    return parser


def parse_cases(values):
    pairs = [tuple(map(int, value.split(":"))) for value in values]
    if len(set(pairs)) != len(pairs) or any(len(p) != 2 or p[0] < 1 or p[1] < 2 for p in pairs):
        raise ValueError("Cases must be unique positive RECORDS:FANOUT pairs")
    return pairs


def terminal_status(events, expired):
    if expired:
        return "TIME_BUDGET_EXHAUSTED"
    latest = {}
    for event in events:
        key = tuple(event.get(name) for name in ("role", "dataset", "records", "fanout", "cap_mode", "arm", "repetition"))
        latest[key] = event["status"]
    return "COMPLETE" if all(status == "COMPLETE" for status in latest.values()) else "COMPLETE_WITH_INCOMPLETE_CASES"


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.summarize:
        summarize(args.summarize)
        return 0
    if (args.output is None) == (args.resume is None):
        parser.error("Specify exactly one output or resume directory")
    try:
        cases, ablations, capped = parse_cases(args.cases), set(parse_cases(args.ablation_cases)), set(parse_cases(args.cap_cases))
        if not cases or min(args.candidate_budget, args.post_parent_budget, args.proposal_limit,
            args.model_fit_limit, args.steps, args.query_count, args.leaf_capacity, args.max_qubits,
            args.timing_repetitions) < 1 or min(args.sample_seed, args.query_seed, args.bound_analysis_limit,
            args.max_native_gates) < 0 or len(set(args.datasets)) != len(args.datasets):
            raise ValueError("Invalid budgets, seeds or repeated datasets")
        if not all(math.isfinite(v) and v > 0 for v in (args.time_budget, args.case_timeout, args.max_rss_gb)) or not math.isfinite(args.epsilon) or not 0 < args.epsilon < 1:
            raise ValueError("Invalid accuracy or worker guard")
    except ValueError as error:
        parser.error(str(error))
    output = (args.output or args.resume).resolve()
    if args.output and output.exists() and any(output.iterdir()):
        parser.error("New output must be empty; use resume")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".study.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = {name: str(value.resolve()) if isinstance(value, Path) else value for name, value in vars(args).items()
                if name not in ("output", "resume", "summarize", "time_budget")}
    identity = dict(settings=settings, source_hashes=source_hashes(), runtime=circuit_runtime())
    manifest_path = output / "manifest.json"
    previous = base._read_checked(manifest_path) if manifest_path.exists() else None
    if previous is not None and previous["identity"] != identity:
        raise ValueError("Resume requires identical sources, runtime and scientific settings")
    if previous is None:
        if args.resume:
            raise ValueError("No manifest to resume")
        base._save_checked(manifest_path, dict(format="qnai.certified_study.v1", identity=identity,
            base_sha="e8d63efbfc437c887c4954a7470a14cd4ab2aa8a",
            implementation_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            cache_policy="Independent initially cold operation-profile cache per arm/repetition; within-arm identity reuse allowed",
            case_priority=cases, excluded_small_configs="1K/F128 and 4K/F16 deferred to preserve matched larger-case opportunity",
            normalized_coordinates="UNAVAILABLE; no unproved kernel enabled"))
    runtime = base._read_checked(output / "runtime.json") if (output / "runtime.json").exists() else dict(elapsed_seconds=0, workers=[])
    started, elapsed = time.monotonic(), runtime["elapsed_seconds"]
    deadline = started + max(0, args.time_budget - elapsed)
    events = list(runtime["workers"])
    def checkpoint(status):
        base._save_checked(output / "runtime.json", dict(status=status,
            elapsed_seconds=elapsed + time.monotonic() - started, time_budget=args.time_budget, workers=events))
        summarize(output)
    common = dict(study_kind="certified-learned", study_output=str(output), source_hashes=identity["source_hashes"],
        runtime=identity["runtime"], candidate_budget=args.candidate_budget, proposal_limit=args.proposal_limit,
        bound_analysis_limit=args.bound_analysis_limit, model_fit_limit=args.model_fit_limit,
        refinement_steps=args.steps, lookahead=None, query_count=args.query_count,
        sample_seed=args.sample_seed, query_seed=args.query_seed, leaf_capacity=args.leaf_capacity,
        epsilon=args.epsilon, max_native_gates=args.max_native_gates,
        independent_cold_cache=True)
    try:
        checkpoint("RUNNING")
        if time.monotonic() >= deadline:
            checkpoint("TIME_BUDGET_EXHAUSTED")
            return 0
        preflight = output / "native_preflight"
        if not (preflight / "result.json").exists():
            event = base._launch(dict(common, output=str(preflight), native_preflight=True), deadline,
                                 args.case_timeout, args.max_rss_gb)
            events.append(dict(role="native_preflight", **event))
            if event["status"] != "COMPLETE":
                checkpoint("PREFLIGHT_INCOMPLETE")
                return 1
        else:
            validation = base._read_checked(preflight / "result.json")
            if validation["preflight"] != "PASS" or validation["source_hashes"] != identity["source_hashes"]:
                raise ValueError("Native preflight identity or outcome changed")
        sources, packaged = {}, {}
        for dataset in args.datasets:
            path = getattr(args, dataset).resolve()
            name = "books_200M_uint32" if dataset == "books" else "fb_200M_uint64"
            sources[dataset] = verify_source(path, name) if path.exists() else None
            released_path = ROOT / "results/real_release" / (name + "_8") / "records.json"
            tracked = subprocess.check_output(["git", "show", "HEAD:" + str(released_path.relative_to(ROOT))], cwd=ROOT)
            if tracked != released_path.read_bytes():
                raise ValueError("Packaged real sample differs from versioned artifact")
            packaged[dataset] = (Records.from_dict(json.loads(tracked)),
                                  json.loads(released_path.with_name("provenance.json").read_text()))
            sample, provenance = packaged[dataset]
            if not provenance.get("checksum_verified") or provenance["native_key_width"] != sample.key_width:
                raise ValueError("Packaged native data provenance invalid")
            if sources[dataset] is not None:
                raw = np.memmap(path, dtype=f"<u{sample.key_width//8}", offset=8, mode="r",
                                shape=(sources[dataset]["source_records"],))
                if tuple(map(int, raw[list(sample.payloads)])) != sample.keys:
                    raise ValueError("Packaged records differ from verified original source ordinals")
                del raw
        def run_arm(dataset, records, record_path, sample_sha, fanout, cap_mode, arm, cap, scope, repetition=0):
            folder = output / "cases" / (dataset + "_" + scope) / f"{records.n}_{fanout}" / cap_mode / str(repetition) / arm
            result_path = folder / "result.json"
            if (report := completed_case(result_path)) is not None:
                if report["source_hashes"] != identity["source_hashes"] or report["records_fingerprint"] != records.fingerprint:
                    raise ValueError("Completed arm provenance changed")
                return report
            if result_path.exists():
                result_path.rename(folder / ("incomplete_result_attempt_" + str(len(events)) + ".json"))
            if time.monotonic() >= deadline:
                return None
            workload = make_workload(records, args.query_count, args.query_seed)
            settings_arm = arm_settings(arm, min(4, args.candidate_budget) if scope == "packaged_real_preflight" else args.candidate_budget,
                min(3, args.post_parent_budget) if scope == "packaged_real_preflight" else args.post_parent_budget, args.steps)
            job = dict(common, **settings_arm, output=str(folder), dataset=dataset, arm=arm, fanout=fanout,
                cap_mode=cap_mode, repetition=repetition, max_qubits=cap, evidence_scope=scope,
                records_file=str(record_path), records_sha256=sample_sha, records_fingerprint=records.fingerprint,
                workload_fingerprint=workload["fingerprint"], source=dict(sources[dataset] or packaged[dataset][1]),
                circuit_cache_dir=str(folder / "cold_profile_cache"))
            if (folder / "cold_profile_cache").exists() and any((folder / "cold_profile_cache").rglob("*.json")):
                job["independent_cold_cache"] = False
                job["cache_temperature"] = "RESUMED_WITHIN_ARM_NOT_COLD"
            if arm in ("insertion", "exact-post-parent"):
                folder.mkdir(parents=True, exist_ok=True)
                parent_folder = folder.parent / "adaptive-exact"
                parent_result = parent_folder / "result.json"
                parent = completed_case(parent_result)
                if parent is None:
                    base._save_checked(folder / "not_run.json", dict(status="NOT_RUN_PARENT_UNAVAILABLE"))
                    return None
                parent_path = parent_folder / "selected_snapshot.json"
                job.update(initial_parent=str(parent_path), initial_parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
                    parent_construction=dict(arm="adaptive-exact", evaluations=parent["effective_evaluations"],
                        seconds=parent["selection_seconds"], objective=parent["objective_native_gates"],
                        source_result_sha256=hashlib.sha256(parent_result.read_bytes()).hexdigest(),
                        scope="Attribution diagnostic; parent construction plus post-parent budget, not a budget-16 competitor"))
            if source_hashes() != identity["source_hashes"]:
                raise ValueError("Sources changed during frozen study")
            print(f"START {dataset} N={records.n} fanout={fanout} cap={cap_mode} arm={arm} repetition={repetition}", flush=True)
            event = base._launch(job, deadline, args.case_timeout, args.max_rss_gb)
            events.append(dict(dataset=dataset, records=records.n, fanout=fanout, cap_mode=cap_mode,
                               arm=arm, repetition=repetition, **event))
            checkpoint("RUNNING")
            if event["status"] == "INTERRUPTED":
                raise KeyboardInterrupt()
            if event["status"] == "FAILED":
                raise RuntimeError("Worker failed; stop for correctness review: " + str(folder))
            return completed_case(result_path)
        schedule = [(8, cases[0][1], "packaged_real_preflight"), *([] if args.smoke else
                    [(n, f, "real_nested_pilot") for n, f in cases])]
        for count, fanout, scope in schedule:
            for dataset in args.datasets:
                source = sources[dataset]
                if scope != "packaged_real_preflight" and source is None:
                    base._save_checked(output / f"{dataset}_{count}_{fanout}_unavailable.json", dict(status="NOT_RUN_SOURCE_UNAVAILABLE"))
                    events.append(dict(dataset=dataset, records=count, fanout=fanout, status="NOT_RUN_SOURCE_UNAVAILABLE"))
                    continue
                if time.monotonic() >= deadline:
                    checkpoint("TIME_BUDGET_EXHAUSTED")
                    return 0
                if scope != "packaged_real_preflight" and count >= 10000 and (
                        deadline - time.monotonic() < 3 * args.case_timeout or
                        terminal_status([e for e in events if e.get("arm") in PRIMARY], False) != "COMPLETE"):
                    events.append(dict(dataset=dataset, records=count, fanout=fanout,
                        status="NOT_RUN_MATCHED_GROUP_TIME_OR_SMALL_PARITY_LIMIT"))
                    checkpoint("RUNNING")
                    continue
                if source is not None:
                    base.check_source_identity(getattr(args, dataset), source.identity)
                records, record_path, sample_sha = base._sample(packaged[dataset][0] if scope == "packaged_real_preflight" else None,
                    getattr(args, dataset), source, dataset + "_" + scope, output, args.sample_seed, count)
                if source is not None:
                    base.check_source_identity(getattr(args, dataset), source.identity)
                for arm in PRIMARY:
                    run_arm(dataset, records, record_path, sample_sha, fanout, "wide", arm, args.max_qubits, scope)
                group = output / "cases" / (dataset + "_" + scope) / f"{count}_{fanout}" / "wide/0"
                if scope == "packaged_real_preflight" and not all(completed_case(group / arm / "result.json") for arm in PRIMARY):
                    checkpoint("PACKAGED_PREFLIGHT_INCOMPLETE")
                    return 1
                if scope == "real_nested_pilot" and (count, fanout) in ablations:
                    for arm in ("one-step", "regression"):
                        run_arm(dataset, records, record_path, sample_sha, fanout, "wide", arm, args.max_qubits, scope)
                if scope == "real_nested_pilot" and (count, fanout) in capped:
                    balanced = group / "separator/result.json"
                    if (balanced_report := completed_case(balanced)) is not None:
                        cap = balanced_report["peak_qubits"]
                        for arm in ("adaptive-exact", "insertion", "exact-post-parent", "certified-learned"):
                            run_arm(dataset, records, record_path, sample_sha, fanout, "strict", arm, cap, scope)
                        if (count, fanout) in ablations:
                            run_arm(dataset, records, record_path, sample_sha, fanout, "strict", "gate-only", cap, scope)
                if scope == "real_nested_pilot" and dataset == args.datasets[0] and (count, fanout) == cases[0]:
                    for repetition in range(1, args.timing_repetitions):
                        for arm in ("adaptive-exact", "certified-learned"):
                            run_arm(dataset, records, record_path, sample_sha, fanout, "wide", arm,
                                    args.max_qubits, "cold_timing_replica", repetition)
        checkpoint(terminal_status(events, time.monotonic() >= deadline))
        return 0
    except BaseException as error:
        base._save_checked(output / "failure.json", dict(error_type=type(error).__name__, reason=str(error)))
        checkpoint("INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED")
        raise
