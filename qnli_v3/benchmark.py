from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import qiskit

from .construction import propose_candidates
from .datasets import sample_source, verify_source
from .model import Snapshot
from .planner import _write_json, candidate_cost, evaluate_candidate
from .workloads import query_workload


def source_hashes(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    paths = list((root / "qnli_v3").glob("*.py"))
    paths.extend((root / "qnli_v3" / "phase_plans").glob("*.json"))
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def matched_matrix(records, output, *, budget_per_arm=4, query_count=16, query_seed=42,
                   proposal_settings=None, compile_settings=None, ablations=True,
                   provenance=None):
    if isinstance(budget_per_arm, bool) or not isinstance(budget_per_arm, int) or budget_per_arm < 1:
        raise ValueError("Each experimental arm needs a positive evaluation budget")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Benchmark output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    workload = query_workload(records, query_count, query_seed)
    _write_json(output / "workload.json", workload)
    _write_json(output / "records.json", records.to_dict())
    _write_json(output / "provenance.json", dict(provenance or {}, source_hashes=source_hashes(),
        python=platform.python_version(), numpy=np.__version__, qiskit=qiskit.__version__))
    proposals = dict(proposal_settings or {})
    proposals.update(traversals=("path",), preparations=("compact",), lookups=("direct",))
    proposals.setdefault("auto_tiles", True)
    specs, proposal_report = propose_candidates(records, **proposals)
    groups = {name: [] for name in ("separator_direct", "separator_tile", "learned_direct", "learned_tile")}
    for spec in specs:
        groups[("learned" if spec.learned else "separator") + "_" + spec.access].append(spec)
    _write_json(output / "proposed_candidates.json", {
        "generation": proposal_report, "budget_per_arm": budget_per_arm,
        "arms": {name: [dict(identifier=s.identifier, spec=asdict(s)) for s in values] for name, values in groups.items()}})
    report = {"format": "qnli_v3.matched_matrix.v1", "records_fingerprint": records.fingerprint,
              "workload_fingerprint": workload["fingerprint"], "arms": {}, "ablations": [],
              "settings": dict(compile_settings or {}), "budget_per_arm": budget_per_arm,
              "selection": "native gates, peak qubits, depth, classical bytes, canonical identifier",
              "scope": "finite candidate search with equal evaluation caps; no universal improvement claim",
              "legacy_range_comparison": "actual count-selected calibrated prefix circuit; no quantum division/trigonometric arithmetic comparison is claimed",
              "hardware_throughput": None, "hardware_throughput_status": "NOT_MEASURED"}
    settings = dict(compile_settings or {})
    for name, candidates in groups.items():
        arm = {"proposed": len(candidates), "evaluated": [], "selected": None,
               "omitted_by_budget": max(0, len(candidates) - budget_per_arm)}
        report["arms"][name] = arm
        for index, spec in enumerate(candidates[:budget_per_arm]):
            folder = output / name / f"candidate_{index:04d}"
            result = evaluate_candidate(records, spec, folder, **settings)
            result["candidate_id"] = index
            arm["evaluated"].append(result)
            feasible = [row for row in arm["evaluated"] if candidate_cost(row) is not None]
            arm["selected"] = min(feasible, key=candidate_cost)["candidate_id"] if feasible else None
            _write_json(output / "matrix.json", report)
        arm["status"] = "SELECTED" if arm["selected"] is not None else "NO_CERTIFIED_FEASIBLE_CANDIDATE"
    selected_arms = [(candidate_cost(arm["evaluated"][arm["selected"]]), name, arm["selected"])
                     for name, arm in report["arms"].items() if arm["selected"] is not None]
    overall = min(selected_arms) if selected_arms else None
    report["builder_selected"] = None if overall is None else dict(arm=overall[1], candidate_id=overall[2])
    if ablations:
        for name, arm in report["arms"].items():
            if arm["selected"] is None:
                continue
            selected = arm["evaluated"][arm["selected"]]
            frozen = Snapshot.load(output / name / f"candidate_{arm['selected']:04d}" / "snapshot.json")
            from .model import layout_from_snapshot
            spec = next(s for s in groups[name] if s.identifier == selected["canonical_layout_identifier"])
            frozen_spec = replace(spec, layout=layout_from_snapshot(frozen).to_dict())
            variants = [("full_id", replace(frozen_spec, traversal="full_id")),
                        ("level_id", replace(frozen_spec, traversal="level_id")),
                        ("recursive_range", replace(frozen_spec, preparation="recursive")),
                        ("calibrated_range", replace(frozen_spec, preparation="calibrated")),
                        ("select_swap", replace(frozen_spec, lookup="select_swap", swap_size=2))]
            for label, variant in variants:
                folder = output / "ablations" / name / label
                result = evaluate_candidate(records, variant, folder, **settings)
                if (folder / "snapshot.json").exists():
                    restored = Snapshot.load(folder / "snapshot.json")
                    if restored.nodes != frozen.nodes:
                        raise ValueError("Ablation changed the frozen topology or model coefficients")
                report["ablations"].append(dict(arm=name, variant=label, result=result,
                    frozen_layout=True, comparison_scope="same frozen node spans, modes and coefficients"))
                _write_json(output / "matrix.json", report)
    _write_json(output / "matrix.json", report)
    return report


def benchmark_sources(paths, sizes, output, *, sample_seed=42, **settings):
    sizes = tuple(sizes)
    if not sizes or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes):
        raise ValueError("Real-data sizes must be positive integers")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Benchmark output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    report = {"format": "qnli_v3.real_suite.v1", "sample_seed": sample_seed, "cases": [],
              "key_transformation": "NONE", "source_hashes": source_hashes(),
              "workloads": "independent present/absent point queries and variable-selectivity inclusive ranges"}
    for path in map(Path, paths):
        started = time.perf_counter()
        source = verify_source(path, path.name)
        source_seconds = time.perf_counter() - started
        for count in sizes:
            records, provenance = sample_source(path, count, sample_seed, source=source)
            provenance["source_verification_seconds"] = source_seconds
            folder = output / f"{path.name}_{count}"
            result = matched_matrix(records, folder, provenance=provenance, **settings)
            report["cases"].append(dict(dataset=path.name, records=count, folder=folder.name,
                selected={name: arm["selected"] for name, arm in result["arms"].items()}))
            _write_json(output / "suite.json", report)
    return report
