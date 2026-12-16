from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import qiskit

from .model import Records
from .planner import CandidateSpec, _write_json, plan


def load_books(path, count, seed):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Books sample size must be positive")
    from .datasets import sample_source
    return sample_source(path, count, seed, name="books_200M_uint32")


def _positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def _nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return result


def _parser():
    parser = argparse.ArgumentParser(prog="qnli-v3")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("pytest_args", nargs=argparse.REMAINDER)
    replay = commands.add_parser("replay")
    replay.add_argument("--run", type=Path, required=True)
    replay.add_argument("--candidate", type=_nonnegative)
    replay.add_argument("--operation", choices=["point", "range", "both"], default="both")
    replay.add_argument("--output", type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--sources", type=Path, nargs="+", required=True)
    benchmark.add_argument("--sizes", type=_positive, nargs="+", default=[16, 32, 100])
    benchmark.add_argument("--sample-seed", type=_nonnegative, default=42)
    benchmark.add_argument("--query-seed", type=_nonnegative, default=42)
    benchmark.add_argument("--query-count", type=_positive, default=16)
    benchmark.add_argument("--budget-per-arm", type=_positive, default=4)
    benchmark.add_argument("--fanouts", type=_positive, nargs="+", default=[2, 4, 8])
    benchmark.add_argument("--precisions", type=_nonnegative, nargs="+", default=[0, 8, 16, 32])
    benchmark.add_argument("--precision-policy", choices=["auto", "fixed"], default="auto")
    benchmark.add_argument("--leaf-capacities", type=_positive, nargs="+", default=[16])
    benchmark.add_argument("--max-layouts", type=_positive, default=8)
    benchmark.add_argument("--max-proposals", type=_positive, default=128)
    benchmark.add_argument("--epsilon", type=float, default=1e-6)
    benchmark.add_argument("--point-calls", type=_nonnegative, default=1)
    benchmark.add_argument("--range-calls", type=_nonnegative, default=1)
    benchmark.add_argument("--max-qubits", type=_positive, default=1024)
    benchmark.add_argument("--max-logical-gates", type=_positive, default=1000000)
    benchmark.add_argument("--max-native-gates", type=_positive, default=3000000)
    benchmark.add_argument("--case-timeout", type=float, default=120)
    benchmark.add_argument("--ablations", action=argparse.BooleanOptionalAction, default=True)
    benchmark.add_argument("--save-circuits", action="store_true")
    benchmark.add_argument("--output", type=Path, required=True)
    timing = commands.add_parser("time")
    timing.add_argument("--candidate", type=Path, required=True)
    timing.add_argument("--query-count", type=_positive, default=8)
    timing.add_argument("--query-seed", type=_nonnegative, default=42)
    timing.add_argument("--repetitions", type=_positive, default=3)
    timing.add_argument("--warmup", type=_nonnegative, default=1)
    timing.add_argument("--max-logical-gates", type=_positive, default=200000)
    timing.add_argument("--timeout", type=float, default=120)
    timing.add_argument("--max-states", type=_positive, default=200000)
    timing.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("build")
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--books", type=Path)
    inputs.add_argument("--sosd", type=Path)
    run.add_argument("--dataset", choices=["books_200M_uint32", "fb_200M_uint64", "wiki_ts_200M_uint64", "osm_cellids_800M_uint64"])
    run.add_argument("--records", type=_positive, default=16)
    run.add_argument("--seed", type=_nonnegative, default=42)
    run.add_argument("--fanouts", type=_positive, nargs="+", default=[4])
    run.add_argument("--leaf-capacities", type=_positive, nargs="+", default=[16])
    run.add_argument("--precisions", type=_nonnegative, nargs="+", default=[8, 32])
    run.add_argument("--precision-policy", choices=["auto", "fixed"], default="auto",
                     help="auto treats requested precisions as lower bounds and prevents positive-slope underflow")
    run.add_argument("--tile-sizes", type=_positive, nargs="*", default=[])
    run.add_argument("--compression", choices=["raw", "prefix", "delta"], nargs="+", default=["raw", "prefix", "delta"])
    run.add_argument("--epsilon", type=float, default=1e-6,
                     help="Total coherent state-error allowance over all requested range calls")
    run.add_argument("--max-window", type=_positive)
    run.add_argument("--window-budgets", type=_positive, nargs="*")
    run.add_argument("--builder", choices=["adaptive", "balanced"], default="adaptive")
    run.add_argument("--max-layouts", type=_positive, default=8)
    run.add_argument("--max-proposals", type=_positive, default=128)
    run.add_argument("--max-model-fits", type=_positive, default=100000)
    run.add_argument("--max-depth", type=_nonnegative)
    run.add_argument("--refinement-steps", type=_nonnegative, default=1)
    run.add_argument("--refinement-budget", type=_nonnegative, default=8)
    run.add_argument("--auto-tiles", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--max-tile-candidates", type=_positive, default=4)
    run.add_argument("--corrections", choices=["binary", "count"], nargs="+", default=["binary", "count"])
    run.add_argument("--traversals", choices=["path", "full_id", "level_id"], nargs="+", default=["path"])
    run.add_argument("--lookups", choices=["direct", "select_swap"], nargs="+", default=["direct"])
    run.add_argument("--swap-sizes", type=_positive, nargs="+", default=[2])
    run.add_argument("--preparations", choices=["compact", "recursive", "calibrated"], nargs="+", default=["compact"])
    run.add_argument("--point-calls", type=_nonnegative, default=1)
    run.add_argument("--range-calls", type=_nonnegative, default=1)
    run.add_argument("--max-qubits", type=_positive, default=1024)
    run.add_argument("--max-native-gates", type=_positive, default=3_000_000)
    run.add_argument("--max-logical-gates", type=_positive, default=1_000_000)
    run.add_argument("--case-timeout", type=float, default=120)
    run.add_argument("--candidate-limit", type=_positive, default=128)
    run.add_argument("--save-circuits", action="store_true")
    run.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    parser = _parser()
    args, unknown = parser.parse_known_args(arguments)
    root = Path(__file__).resolve().parents[1]
    if args.command == "verify":
        extra = arguments[1:]
        if extra[:1] == ["--"]:
            extra = extra[1:]
        return subprocess.call([sys.executable, "-m", "pytest", "-q", *extra], cwd=root)
    if unknown:
        parser.error("unrecognized arguments: " + " ".join(unknown))
    if args.command == "replay":
        return replay_run(args, root)
    if args.command == "benchmark":
        from .benchmark import benchmark_sources
        report = benchmark_sources(args.sources, args.sizes, args.output,
            sample_seed=args.sample_seed, budget_per_arm=args.budget_per_arm,
            query_count=args.query_count, query_seed=args.query_seed, ablations=args.ablations,
            proposal_settings=dict(fanouts=tuple(args.fanouts), precisions=tuple(args.precisions),
                leaf_capacities=tuple(args.leaf_capacities), max_layouts=args.max_layouts,
                max_proposals=args.max_proposals, max_qubits=args.max_qubits, precision_policy=args.precision_policy),
            compile_settings={name: getattr(args, name) for name in ("epsilon", "point_calls", "range_calls",
                "max_qubits", "max_logical_gates", "max_native_gates", "case_timeout", "save_circuits")})
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "time":
        from .execution import measure_candidate
        report = measure_candidate(args.candidate, args.output, query_count=args.query_count,
            query_seed=args.query_seed, repetitions=args.repetitions, warmup=args.warmup,
            max_logical_gates=args.max_logical_gates, timeout=args.timeout, max_states=args.max_states)
        print(json.dumps(report, indent=2))
        return 0
    started = time.perf_counter()
    if args.books:
        records, provenance = load_books(args.books, args.records, args.seed)
    elif args.sosd:
        from .datasets import sample_source
        records, provenance = sample_source(args.sosd, args.records, args.seed, name=args.dataset)
    else:
        raw = args.input.read_bytes()
        records = Records.from_dict(json.loads(raw))
        provenance = {"source_sha256": hashlib.sha256(raw).hexdigest(),
                      "kind": "user supplied immutable sorted records"}
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    from .benchmark import source_hashes
    provenance_record = {
        "input": provenance, "input_preparation_seconds": time.perf_counter() - started,
        "records_fingerprint": records.fingerprint, "python": platform.python_version(),
        "qiskit": qiskit.__version__, "numpy": np.__version__, "source_hashes": source_hashes(root),
        "command": sys.argv if argv is None else argv,
        "classical_training": "once per frozen snapshot; excluded from query resource counts",
    }
    from .construction import propose_candidates
    from .adaptive import AdaptivePolicy
    specs, proposals = propose_candidates(records, fanouts=tuple(args.fanouts),
        leaf_capacities=tuple(args.leaf_capacities), precisions=tuple(args.precisions),
        window_budgets=tuple(args.window_budgets) if args.window_budgets else (args.max_window,),
        tile_sizes=tuple(args.tile_sizes), auto_tiles=args.auto_tiles,
        max_qubits=args.max_qubits, max_tile_candidates=args.max_tile_candidates,
        adaptive=args.builder == "adaptive", max_layouts=args.max_layouts,
        max_proposals=args.max_proposals, refinement_steps=args.refinement_steps,
        corrections=tuple(args.corrections), traversals=tuple(args.traversals),
        lookups=tuple(args.lookups), swap_sizes=tuple(args.swap_sizes),
        preparations=tuple(args.preparations), compressions=tuple(args.compression), max_depth=args.max_depth,
        max_model_fits=args.max_model_fits, precision_policy=args.precision_policy)
    refinement = AdaptivePolicy(fanout_choices=tuple(args.fanouts), precision_choices=tuple(args.precisions),
                               leaf_capacity=args.leaf_capacities[0], fallback_fanout=args.fanouts[0],
                               fallback_leaf_capacity=args.leaf_capacities[0], max_window=args.max_window,
                               max_depth=args.max_depth, refinement_steps=args.refinement_steps,
                               max_layouts=args.max_layouts, max_proposals=args.max_proposals,
                               max_evaluations=max(1, args.refinement_budget + 1), max_model_fits=args.max_model_fits,
                               precision_policy=args.precision_policy) if args.builder == "adaptive" and args.refinement_steps else None
    report = plan(records, specs, args.output, candidate_limit=args.candidate_limit, provenance=provenance_record,
                  proposal_report=proposals, refinement_policy=refinement,
                  refinement_budget=args.refinement_budget,
                  epsilon=args.epsilon, point_calls=args.point_calls, range_calls=args.range_calls,
                  max_qubits=args.max_qubits, max_native_gates=args.max_native_gates,
                  max_logical_gates=args.max_logical_gates, case_timeout=args.case_timeout,
                  save_circuits=args.save_circuits)
    print(json.dumps({key: report[key] for key in ("status", "selected_candidate", "proposed_candidates", "omitted_by_candidate_limit")}, indent=2))
    for candidate in report["evaluated"]:
        print(json.dumps({key: candidate[key] for key in ("candidate_id", "status", "peak_qubits", "objective_native_gates", "reason") if key in candidate}))
    return 0 if report["status"] == "SELECTED" else 2


def replay_run(args, root):
    from qiskit import qpy
    from .circuits import build_point, build_range
    from .model import Snapshot
    from .resources import native_compile

    report = json.loads((args.run / "plan.json").read_text())
    candidate_id = report["selected_candidate"] if args.candidate is None else args.candidate
    if candidate_id is None:
        raise ValueError("The run has no selected candidate")
    if (args.run / "provenance.json").exists():
        provenance = json.loads((args.run / "provenance.json").read_text())
        for name, digest in provenance.get("source_hashes", {}).items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Implementation differs from the frozen run. Restore its recorded source version before replay.")
    folder = args.run / f"candidate_{candidate_id:04d}"
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "CERTIFIED_FEASIBLE":
        raise ValueError("Only a completed feasible candidate can be replayed")
    snapshot = Snapshot.load(folder / "snapshot.json")
    if snapshot.snapshot_hash != result["snapshot_hash"]:
        raise ValueError("Result and snapshot hashes disagree")
    if args.output is not None:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Replay output must be a new or empty directory")
        args.output.mkdir(parents=True, exist_ok=True)
    memory = {key: result["spec"].get(key, default) for key, default in
              (("access", "direct"), ("tile_core", 1), ("compression", "raw"),
               ("correction", "binary"), ("traversal", "path"), ("lookup", "direct"), ("swap_size", 1))}
    operations = list(result["operations"]) if args.operation == "both" else [args.operation]
    replayed = {}
    for operation in operations:
        if operation not in result["operations"]:
            raise ValueError(f"The frozen workload did not compile {operation}")
        expected = result["operations"][operation]
        from .execution import rebuild_query
        query = rebuild_query(snapshot, result, operation)
        native, metrics = native_compile(query.circuit, epsilon=expected["synthesis_epsilon_target"],
                                          max_gates=None, max_logical_gates=None,
                                          rotation_catalog=expected["rotation_catalog"])
        fields = ("logical_qubits", "logical_gates", "logical_operations", "native_gates", "native_operations", "t_depth", "circuit_depth")
        if any(metrics[key] != expected[key] for key in fields):
            raise ValueError("Replayed resources differ from the frozen circuit")
        replayed[operation] = {"status": "IDENTICAL_RESOURCES", "native_gates": metrics["native_gates"],
                               "qubits": metrics["logical_qubits"]}
        if args.output is not None:
            with (args.output / f"{operation}_native.qpy").open("wb") as stream:
                qpy.dump(native, stream)
    print(json.dumps(replayed, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        raise SystemExit(str(error)) from error
