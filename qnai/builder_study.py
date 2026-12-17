import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np

from qnli_v3.datasets import verify_source
from qnli_v3.model import BuilderConfig, Records
from qnli_v3.planner import _write_json

from .adaptive_build import select_snapshot
from .crossover import MEMORY, ROOT, _file_identity, fingerprint, make_workload, nested_ordinals, source_hashes
from .profile_cache import circuit_runtime, circuit_sources


class HistoricalProfiles:
    def __init__(self, study, dataset, fanout, records, workload, config):
        self.study, self.dataset, self.fanout = Path(study), dataset, fanout
        self.records, self.workload, self.config = records, workload, config
        self.manifest = json.loads((self.study / "manifest.json").read_text())
        if circuit_sources(self.manifest["source_hashes"]) != circuit_sources(source_hashes()):
            raise ValueError("Historical results use a different quantum circuit implementation")
        runtime = circuit_runtime()
        if any(self.manifest.get(name) != runtime[name] for name in ("python", "numpy", "qiskit")):
            raise ValueError("Historical results use different Python, NumPy or Qiskit versions")
        self.folder = self.study / "cases" / dataset / "subset_0" / f"fanout_{fanout}" / str(records.n)
        settings = self.manifest["settings"]
        self.context = fingerprint(dict(revision=fingerprint(self.manifest["source_hashes"]),
            records=records.fingerprint, workload=workload, config=config.to_dict(),
            candidate_limit=settings["adaptive_candidates"], model_fit_limit=settings["adaptive_model_fits"],
            refinement_steps=settings["adaptive_refinement_steps"], max_qubits=settings["max_qubits"],
            max_native_gates=settings["max_native_gates"], memory=MEMORY))
        self.hits = 0

    def __call__(self, snapshot, layout, operation):
        identity = fingerprint(layout.root.to_dict())
        path = self.folder / "learned/selection_checkpoints" / identity / f"{operation}.json"
        if not path.exists():
            return None
        saved = json.loads(path.read_text())
        checksum = saved.pop("checksum", None)
        if checksum != fingerprint(saved) or saved.get("context") != self.context or saved.get("layout") != identity or saved.get("operation") != operation:
            raise ValueError("Historical candidate provenance or checksum does not match")
        profile = saved["profile"]
        if profile["query_metadata"]["snapshot_hash"] != snapshot.snapshot_hash:
            return None
        profile["cache_source"] = "validated_historical_candidate"
        profile["historical_provenance"] = dict(study=str(self.study), checkpoint=str(path),
            source_revision_id=fingerprint(self.manifest["source_hashes"]))
        self.hits += 1
        return profile

    def verify_reference(self, report):
        old = json.loads((self.folder / "learned/adaptive_selection.json").read_text())
        expected = {row["canonical_layout_identifier"]: row for row in old["candidates"]}
        actual = {row["canonical_layout_identifier"]: row for row in report["candidates"]}
        if set(expected) != set(actual) or report["selected_layout"] != old["selected_layout"]:
            raise ValueError("Legacy search failed to reproduce the existing candidate set or selection")
        for identity, row in actual.items():
            for field in ("operations", "objective_native_gates", "peak_qubits", "learned_nodes", "tree_height"):
                if row[field] != expected[identity][field]:
                    raise ValueError("Legacy search changed a completed candidate resource result")


def _selected(report):
    return next(row for row in report["candidates"] if row["canonical_layout_identifier"] == report["selected_layout"])


def summarize(output):
    output = Path(output)
    reports = []
    for path in sorted((output / "cases").glob("*/*/*/*/selection.json")):
        report = json.loads(path.read_text())
        checksum = report.pop("checksum", None)
        if checksum != fingerprint(report):
            raise ValueError("Builder study selection checksum does not match")
        reports.append(report)
    lookup = {(r["dataset"], r["fanout"], r["candidate_budget"], r["builder"]): r for r in reports}
    rows = []
    for report in reports:
        selection = report["selection"]
        chosen = _selected(selection)
        baseline = selection["candidates"][0]
        learned = [row for row in selection["candidates"] if row["learned_nodes"] > 0 and row["status"] == "FEASIBLE"]
        best_learned = min(learned, key=lambda row: (row["objective_native_gates"], row["peak_qubits"], row["canonical_layout_identifier"]), default=None)
        old = lookup.get((report["dataset"], report["fanout"], report["candidate_budget"], "legacy"))
        old_selected = None if old is None else _selected(old["selection"])
        for operation in ("point", "range"):
            metrics, base = chosen["operations"][operation], baseline["operations"][operation]
            row = dict(dataset=report["dataset"], records=report["records"], fanout=report["fanout"],
                leaf_capacity=report["leaf_capacity"], candidate_budget=report["candidate_budget"],
                builder=report["builder"], operation=operation, selected_source=chosen["source"],
                selected_height=chosen["tree_height"], selected_learned_nodes=chosen["learned_nodes"],
                selected_native_gates=metrics["native_gates"], selected_peak_qubits=metrics["peak_qubits"],
                separator_native_gates=base["native_gates"], separator_peak_qubits=base["peak_qubits"],
                native_gates_ratio=metrics["native_gates"] / base["native_gates"],
                peak_qubits_ratio=metrics["peak_qubits"] / base["peak_qubits"],
                native_gates_ratio_to_legacy=None if old_selected is None else metrics["native_gates"] / old_selected["operations"][operation]["native_gates"],
                peak_qubits_ratio_to_legacy=None if old_selected is None else metrics["peak_qubits"] / old_selected["operations"][operation]["peak_qubits"],
                best_learned_nodes=None if best_learned is None else best_learned["learned_nodes"],
                best_learned_height=None if best_learned is None else best_learned["tree_height"],
                best_learned_gate_ratio=None if best_learned is None else best_learned["operations"][operation]["native_gates"] / base["native_gates"],
                best_learned_qubit_ratio=None if best_learned is None else best_learned["operations"][operation]["peak_qubits"] / base["peak_qubits"],
                evaluated_candidates=len(selection["candidates"]),
                evaluated_learned_candidates=len(learned), historical_profile_hits=report["historical_profile_hits"],
                circuit_cache_hits=selection["circuit_cache_hits"], elapsed_seconds=report["elapsed_seconds"])
            rows.append(row)
    if rows:
        with (output / "ratios.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _write_json(output / "summary.json", dict(format="qnai.builder_study_summary.v1", rows=rows,
        completed_selections=len(reports), hardware_throughput="NOT_MEASURED",
        interpretation="Ratios use the matched balanced separator. Pure separator restructures are not learned gains. Counts include complete coherent point/range circuits and cleanup."))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qnai builder-study")
    parser.add_argument("--datasets", nargs="+", choices=("books", "facebook"), default=["books", "facebook"])
    parser.add_argument("--records", type=int, default=100000)
    parser.add_argument("--fanouts", nargs="+", type=int, default=[16, 128, 512])
    parser.add_argument("--candidate-budgets", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--builders", nargs="+", choices=("legacy", "diverse", "provable", "certified-learned"),
                        default=["legacy", "diverse"])
    parser.add_argument("--leaf-capacity", type=int, default=16)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--query-seed", type=int, default=43)
    parser.add_argument("--query-count", type=int, default=64)
    parser.add_argument("--epsilon", type=float, default=1e-10)
    parser.add_argument("--model-fit-limit", type=int, default=1000000)
    parser.add_argument("--refinement-steps", type=int, default=1)
    parser.add_argument("--max-qubits", type=int, default=100000)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--books", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/books_200M_uint32")
    parser.add_argument("--facebook", type=Path, default=ROOT.parent / "qnli_v2/data/sosd/fb_200M_uint64")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.records, args.leaf_capacity, args.query_count, args.model_fit_limit, args.max_qubits,
           *args.candidate_budgets) < 1 or min(args.fanouts) < 2 or args.refinement_steps < 0:
        parser.error("Records, capacities and budgets must be positive, with fanouts at least two")
    if min(args.sample_seed, args.query_seed) < 0 or not math.isfinite(args.epsilon) or not 0 < args.epsilon < 1:
        parser.error("Seeds must be nonnegative and epsilon must lie strictly between zero and one")
    args.fanouts = list(dict.fromkeys(args.fanouts))
    args.candidate_budgets = sorted(set(args.candidate_budgets))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".study.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError("Another process is writing this builder study") from error
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key != "output"}
    identity = dict(settings=settings, source_hashes=source_hashes(), runtime=circuit_runtime())
    manifest = output / "study_manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity:
            raise ValueError("Builder study resume requires unchanged settings and source files")
    else:
        _write_json(manifest, dict(format="qnai.builder_study.v1", identity=identity))
    started = time.perf_counter()
    completed = 0
    for dataset in args.datasets:
        path = getattr(args, dataset).resolve()
        source = verify_source(path, "books_200M_uint32" if dataset == "books" else "fb_200M_uint64")
        ordinals = np.sort(nested_ordinals(source["source_records"], args.records, args.sample_seed))
        raw = np.memmap(path, dtype=f"<u{source['native_key_width'] // 8}", offset=8, mode="r", shape=(source["source_records"],))
        records = Records(tuple(map(int, raw[ordinals])), tuple(map(int, ordinals)), source["native_key_width"], 32)
        del raw, ordinals
        if tuple(_file_identity(path)) != source.identity:
            raise ValueError("The SOSD source changed while sampling")
        workload = make_workload(records, args.query_count, args.query_seed)
        _write_json(output / f"{dataset}_provenance.json", dict(source=source,
            records_fingerprint=records.fingerprint, workload=workload,
            sampling="Identical nested uniform source-ordinal sample as crossover; no key transformations"))
        for fanout in args.fanouts:
            config = BuilderConfig(fanouts=(fanout,), leaf_capacity=args.leaf_capacity,
                precisions=(0,), epsilon=args.epsilon, precision_policy="auto")
            historical = None if args.reference_run is None else HistoricalProfiles(args.reference_run,
                dataset, fanout, records, workload, config)
            for budget in args.candidate_budgets:
                for builder in args.builders:
                    if source_hashes() != identity["source_hashes"]:
                        raise ValueError("Source files changed during this builder study")
                    case = output / "cases" / dataset / str(fanout) / str(budget) / builder
                    result_path = case / "selection.json"
                    if result_path.exists():
                        prior = json.loads(result_path.read_text())
                        checksum = prior.pop("checksum", None)
                        if checksum != fingerprint(prior) or prior.get("source_hashes") != identity["source_hashes"]:
                            raise ValueError("Refusing an incompatible or corrupted completed selection")
                        completed += 1
                        continue
                    case.mkdir(parents=True, exist_ok=True)
                    print(f"START {dataset} N={records.n} fanout={fanout} budget={budget} builder={builder}", flush=True)
                    def progress(details):
                        _write_json(output / "progress.json", dict(dataset=dataset, fanout=fanout,
                            candidate_budget=budget, builder=builder, completed_selections=completed,
                            elapsed_seconds=time.perf_counter() - started, **details))
                    before = 0 if historical is None else historical.hits
                    case_start = time.perf_counter()
                    snapshot, selection = select_snapshot(records, fanout=fanout,
                        leaf_capacity=args.leaf_capacity, precision=0, epsilon=args.epsilon,
                        candidate_limit=budget, model_fit_limit=args.model_fit_limit,
                        refinement_steps=args.refinement_steps, max_qubits=args.max_qubits,
                        max_native_gates=0, workload=workload, checkpoint_dir=case / "checkpoints",
                        search_policy=builder, cost_cache_dir=output / "circuit_cache",
                        reuse_profile=historical, progress=progress)
                    selection.pop("selected_profiles")
                    if historical is not None and builder == "legacy" and budget == historical.manifest["settings"]["adaptive_candidates"]:
                        historical.verify_reference(selection)
                    report = dict(dataset=dataset, records=records.n, fanout=fanout,
                        candidate_budget=budget, builder=builder, leaf_capacity=args.leaf_capacity,
                        selection=selection, historical_profile_hits=0 if historical is None else historical.hits - before,
                        elapsed_seconds=time.perf_counter() - case_start,
                        status="COMPLETE", source_hashes=identity["source_hashes"])
                    report["checksum"] = fingerprint(report)
                    _write_json(result_path, report)
                    completed += 1
                    chosen = _selected(selection)
                    print(f"DONE {dataset} f={fanout} budget={budget} {builder}: {chosen['learned_nodes']} learned nodes, height {chosen['tree_height']}, {chosen['objective_native_gates']:,} total gates", flush=True)
                    summarize(output)
                    del snapshot, selection
    rows = summarize(output)
    _write_json(output / "progress.json", dict(status="COMPLETE", completed_selections=completed,
        elapsed_seconds=time.perf_counter() - started, operation_comparisons=len(rows)))
    lock.close()
    return 0
