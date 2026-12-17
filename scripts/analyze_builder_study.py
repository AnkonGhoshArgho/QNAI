import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

from qnai.adaptive_build import select_snapshot
from qnai.builder_study import HistoricalProfiles
from qnai.counting import count_resources, counting_backend
from qnai.crossover import MEMORY, fingerprint, make_workload, nested_ordinals, source_hashes, validate_classical, validate_widths
from qnai.layout_search import DiverseSearch, _map
from qnai.profile_cache import ProfileCache
from qnli_v3.circuits import build_point, build_range
from qnli_v3.adaptive import AdaptivePolicy
from qnli_v3.datasets import verify_source
from qnli_v3.model import BuilderConfig, LayoutSpec, Records, TreeSpec, build_snapshot, layout_from_snapshot
from qnli_v3.planner import _write_json
import numpy as np


def save_controls(path, rows, controls, identity):
    report = dict(rows=rows, controls=list(controls.values()),
        study_identity=fingerprint(identity), analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime=identity.get("runtime"),
        purpose="Post-selection attribution; these controls do not alter builder selection or consume its candidate budget")
    report["checksum"] = fingerprint(report)
    _write_json(path, report)


def export_evidence(study, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("ratios.csv", "complete_budget_ratios.csv", "matched_topology_controls.json", "builder_budget_ratios.png"):
        if (study / name).exists():
            shutil.copyfile(study / name, destination / name)
    manifest = json.loads((study / "study_manifest.json").read_text())
    settings = manifest["identity"]["settings"]
    datasets = {}
    for name in settings["datasets"]:
        data = json.loads((study / f"{name}_provenance.json").read_text())
        datasets[name] = dict(source=data["source"], records_fingerprint=data["records_fingerprint"],
            workload_fingerprint=data["workload"]["fingerprint"])
    provenance = dict(format="qnai.builder_review_evidence.v1",
        settings={key: value for key, value in settings.items() if key not in ("books", "facebook", "reference_run")},
        source_hashes=manifest["identity"]["source_hashes"], runtime=manifest["identity"]["runtime"],
        dataset_provenance=datasets,
        software_revision=json.loads((study / "software_revision.json").read_text())
            if (study / "software_revision.json").exists() else None,
        reference="Existing builder under identical data, workloads, circuit sources and resource limits",
        metrics="Complete compiled logical circuit gate counts and peak logical qubits; hardware throughput is not measured")
    audit_path = destination / "candidate_audit.jsonl.gz"
    with audit_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for path in sorted((study / "cases").glob("*/*/*/*/selection.json")):
                report = json.loads(path.read_text())
                checksum = report.pop("checksum", None)
                if checksum != fingerprint(report):
                    raise ValueError("Cannot export a selection with a failed checksum")
                context = {key: report[key] for key in ("dataset", "records", "fanout", "leaf_capacity", "candidate_budget", "builder")}
                context["model_fit_limit"] = settings["model_fit_limit"]
                selection = report["selection"]
                search = selection["search"]
                effective_policy = dict(search.get("policy", selection["policy"]))
                if selection["search_policy"] == "diverse" and "policy" not in search:
                    effective_policy["max_proposals"] = max(8 * report["candidate_budget"], 16)
                fitting_work = search.get("model_fit_evaluations")
                if fitting_work is None:
                    fitting_work = {phase: search[phase]["model_fit_evaluations"] for phase in ("generation", "refinement")}
                summary = dict(context, record_type="search_summary",
                    selected_layout=selection["selected_layout"], policy=effective_policy,
                    model_fit_evaluations=fitting_work,
                    fitting_budget_scope="whole_search" if selection["search_policy"] == "diverse" else "per_phase",
                    evaluated_candidates=len(selection["candidates"]),
                    generation_stop_reason=selection["generation_stop_reason"],
                    refinement_stop_reason=selection["refinement_stop_reason"],
                    all_evaluated_correctness_pass=all(row["correctness_status"] == "PASS" for row in selection["candidates"]))
                stream.write((json.dumps(summary, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode())
                for row in selection["search"]["proposals"]:
                    encoded = json.dumps(dict(context, record_type="proposal", proposal=row), sort_keys=True, separators=(",", ":"), allow_nan=False)
                    stream.write((encoded + "\n").encode())
    names = ("ratios.csv", "complete_budget_ratios.csv", "matched_topology_controls.json",
             "builder_budget_ratios.png", "candidate_audit.jsonl.gz")
    provenance["artifact_sha256"] = {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
        for name in names if (destination / name).is_file()}
    _write_json(destination / "provenance.json", provenance)


def complete_budget_comparison(study, checks):
    identity = json.loads((study / "study_manifest.json").read_text())["identity"]
    settings = identity["settings"]
    with (study / "ratios.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    def key(row):
        return tuple(row[name] for name in ("dataset", "fanout", "candidate_budget", "builder", "operation"))
    merged = {key(row): dict(row, model_fit_limit=settings["model_fit_limit"], evidence="primary") for row in rows}
    primary = {key(row): row for row in rows}
    for check in checks:
        check = check.resolve()
        additional = json.loads((check / "study_manifest.json").read_text())["identity"]
        if additional["source_hashes"] != identity["source_hashes"] or additional["runtime"] != identity["runtime"]:
            raise ValueError("Fitting-budget check used different source or library versions")
        if additional["settings"]["model_fit_limit"] <= settings["model_fit_limit"]:
            raise ValueError("A fitting-budget check must increase the fitting allowance")
        for name in ("records", "leaf_capacity", "sample_seed", "query_seed", "query_count", "epsilon", "refinement_steps", "max_qubits"):
            if additional["settings"][name] != settings[name]:
                raise ValueError("Fitting-budget check changed another scientific setting")
        for dataset in additional["settings"]["datasets"]:
            before = json.loads((study / f"{dataset}_provenance.json").read_text())
            after = json.loads((check / f"{dataset}_provenance.json").read_text())
            if before["records_fingerprint"] != after["records_fingerprint"] or before["workload"]["fingerprint"] != after["workload"]["fingerprint"]:
                raise ValueError("Fitting-budget check changed records or queries")
        with (check / "ratios.csv").open() as stream:
            additions = list(csv.DictReader(stream))
        grouped = {}
        for row in additions:
            grouped.setdefault((row["dataset"], row["fanout"], row["candidate_budget"]), []).append(row)
        for group in grouped.values():
            if {(row["builder"], row["operation"]) for row in group} != {
                (builder, operation) for builder in ("legacy", "diverse") for operation in ("point", "range")}:
                raise ValueError("A fitting-budget check must compare both builders and operations")
            if any(int(row["evaluated_candidates"]) < int(row["candidate_budget"]) for row in group):
                raise ValueError("The larger fitting allowance still did not complete its candidate budget")
            if any(int(primary[key(row)]["evaluated_candidates"]) < int(row["candidate_budget"]) for row in group):
                for row in group:
                    merged[key(row)] = dict(row, model_fit_limit=additional["settings"]["model_fit_limit"],
                        evidence="matched_higher_fitting_budget_check")
    values = list(merged.values())
    with (study / "complete_budget_ratios.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def plot_summary(study):
    os.environ.setdefault("MPLCONFIGDIR", str(study / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    path = study / "complete_budget_ratios.csv"
    with (path if path.exists() else study / "ratios.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        key = row["dataset"], int(row["fanout"]), int(row["candidate_budget"]), row["builder"]
        groups.setdefault(key, []).append(row)
    datasets = sorted({key[0] for key in groups})
    fanouts = sorted({key[1] for key in groups})
    colors = dict(zip(fanouts, plt.get_cmap("tab10").colors))
    figure, axes = plt.subplots(2, len(datasets), figsize=(5 * len(datasets), 6), squeeze=False, sharex=True)
    for column, dataset in enumerate(datasets):
        for fanout in fanouts:
            for builder, style in (("legacy", "--"), ("diverse", "-")):
                points = sorted((budget, values) for (name, fan, budget, method), values in groups.items()
                    if (name, fan, method) == (dataset, fanout, builder))
                if not points:
                    continue
                budgets = [budget for budget, _ in points]
                gates = [sum(int(row["selected_native_gates"]) for row in values)
                    / sum(int(row["separator_native_gates"]) for row in values) for _, values in points]
                qubits = [max(int(row["selected_peak_qubits"]) for row in values)
                    / max(int(row["separator_peak_qubits"]) for row in values) for _, values in points]
                for axis, values in zip(axes[:, column], (gates, qubits)):
                    axis.plot(budgets, values, linestyle=style, color=colors[fanout], marker="o", markersize=4)
        axes[0, column].set_title(dataset.capitalize())
        for axis in axes[:, column]:
            axis.axhline(1, color="0.5", linewidth=0.8, linestyle=":")
            axis.grid(axis="y", color="0.92")
            axis.set_xticks(sorted({key[2] for key in groups}))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.2f}"))
            axis.spines[["top", "right"]].set_visible(False)
        axes[1, column].set_xlabel("Candidate evaluation budget")
    axes[0, 0].set_ylabel("Total gates / separator\n(point + range)")
    axes[1, 0].set_ylabel("Peak qubits / separator\n(maximum across point and range)")
    legend = [Line2D([0], [0], color=colors[fanout], label=f"Fanout {fanout}") for fanout in fanouts]
    legend += [Line2D([0], [0], color="0.2", linestyle=style, label=label)
        for style, label in (("--", "Existing builder"), ("-", "Revised builder"))]
    figure.legend(handles=legend, loc="upper center", ncol=len(legend), frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    for suffix in ("png", "pdf"):
        figure.savefig(study / f"builder_budget_ratios.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def reconstruct_diverse(report, records, config):
    selection = report["selection"]
    baseline = build_snapshot(records, config=config, learned=False)
    baseline = replace(baseline, layout=layout_from_snapshot(baseline, name="separator_fallback"))
    policy = AdaptivePolicy.from_dict(selection["policy"])
    proposals = {row["canonical_layout_identifier"]: row for row in selection["search"]["proposals"]
                 if row.get("evaluation_status") == "COMPLETE_CIRCUIT_COSTED"}
    results = {row["canonical_layout_identifier"]: row for row in selection["candidates"]}
    roots = {fingerprint(baseline.layout.root.to_dict()): baseline.layout.root}

    def cost(layout, snapshot):
        return dict(results[fingerprint(layout.root.to_dict())])

    def reconstruct(identity):
        if identity in roots:
            return roots[identity]
        proposal = proposals[identity]
        parent_id = proposal.get("details", {}).get("parent_layout")
        search = DiverseSearch(records, config, policy, baseline, cost)
        if parent_id is None:
            choices = search._seed_proposals()
        else:
            parent = reconstruct(parent_id)
            layout = search.submit(parent, "reconstructed_parent")
            choices = search._neighbors(layout)
        for root, source, details in choices:
            if fingerprint(root.to_dict()) == identity:
                roots[identity] = root
                return root
        raise ValueError("The selected diverse layout could not be reconstructed from its audit")

    root = reconstruct(selection["selected_layout"])
    return build_snapshot(records, config=config, layout=LayoutSpec(root, name="reconstructed_selected"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Attribute selected learned gains using a matched-topology separator control")
    parser.add_argument("study", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("books", "facebook"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--control-cache", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--fit-checks", nargs="+", type=Path, default=[])
    args = parser.parse_args(argv)
    study = args.study.resolve()
    output = (args.output or study).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((study / "study_manifest.json").read_text())
    identity, rows = manifest["identity"], []
    if identity["source_hashes"] != source_hashes():
        raise ValueError("The original builder-study sources are required for exact replay")
    settings = identity["settings"]
    records_by_dataset = {}
    controls = {}
    for path in sorted((study / "cases").glob("*/*/*/*/selection.json")):
        report = json.loads(path.read_text())
        checksum = report.pop("checksum", None)
        if checksum != fingerprint(report):
            raise ValueError("Selection checksum does not match")
        selection = report["selection"]
        chosen = next(row for row in selection["candidates"] if row["canonical_layout_identifier"] == selection["selected_layout"])
        if not chosen["learned_nodes"]:
            continue
        dataset, fanout, budget = report["dataset"], report["fanout"], report["candidate_budget"]
        if args.datasets is not None and dataset not in args.datasets:
            continue
        if dataset not in records_by_dataset:
            source_path = Path(settings[dataset])
            source = verify_source(source_path, "books_200M_uint32" if dataset == "books" else "fb_200M_uint64")
            ordinals = np.sort(nested_ordinals(source["source_records"], settings["records"], settings["sample_seed"]))
            raw = np.memmap(source_path, dtype=f"<u{source['native_key_width'] // 8}", offset=8, mode="r", shape=(source["source_records"],))
            records_by_dataset[dataset] = Records(tuple(map(int, raw[ordinals])), tuple(map(int, ordinals)), source["native_key_width"], 32)
            del raw, ordinals
        records = records_by_dataset[dataset]
        workload = make_workload(records, settings["query_count"], settings["query_seed"])
        config = BuilderConfig(fanouts=(fanout,), leaf_capacity=settings["leaf_capacity"], precisions=(0,), epsilon=settings["epsilon"], precision_policy="auto")
        cache_key = dataset, fanout, chosen["canonical_layout_identifier"]
        if cache_key not in controls:
            if report["builder"] == "diverse":
                snapshot = reconstruct_diverse(report, records, config)
            else:
                historical = None if settings["reference_run"] is None else HistoricalProfiles(settings["reference_run"], dataset, fanout, records, workload, config)
                snapshot, replay = select_snapshot(records, fanout=fanout, leaf_capacity=settings["leaf_capacity"],
                    precision=0, epsilon=settings["epsilon"], candidate_limit=budget,
                    model_fit_limit=settings["model_fit_limit"], refinement_steps=settings["refinement_steps"],
                    max_qubits=settings["max_qubits"], max_native_gates=0, workload=workload,
                    checkpoint_dir=path.parent / "checkpoints", search_policy=report["builder"],
                    cost_cache_dir=study / "circuit_cache", reuse_profile=historical)
                if replay["selected_layout"] != selection["selected_layout"]:
                    raise ValueError("Selected learned layout changed during replay")
                del replay
            validate_classical(snapshot, workload, compact=True)
            root = _map(TreeSpec.from_node(snapshot.root), lambda node, depth:
                replace(node, learned=False, precision=None))
            control = build_snapshot(records, config=config, layout=LayoutSpec(root, name="matched_topology_separator"))
            def topology(node):
                return node.span, node.owned, node.prefix, tuple(topology(child) for child in node.children)
            if topology(control.root) != topology(snapshot.root) or control.path_widths != snapshot.path_widths:
                raise ValueError("The separator control changed the frozen topology")
            validation = validate_classical(control, workload, compact=True)
            cache = ProfileCache(study / "circuit_cache", hashes=source_hashes(), records_id=records.fingerprint,
                workload_id=workload["fingerprint"], memory=MEMORY, epsilon=settings["epsilon"])
            control_cache = ProfileCache(args.control_cache or output / "control_cache", hashes=source_hashes(),
                records_id=records.fingerprint, workload_id=workload["fingerprint"], memory=MEMORY, epsilon=settings["epsilon"])
            operations = {}
            for operation, build in (("point", build_point), ("range", build_range)):
                selected_profile = cache.load(snapshot, operation)
                if selected_profile is None or any(selected_profile["metrics"][key] != chosen["operations"][operation][key]
                    for key in ("native_gates", "peak_qubits", "component_native_gates")):
                    raise ValueError("The reconstructed learned circuit differs from its original counted profile")
                profile = control_cache.load(control, operation)
                if profile is None:
                    profile = cache.load(control, operation)
                if profile is None:
                    with counting_backend():
                        query = build(control, **MEMORY)
                    allowance = query.metadata.get("preparation", {}).get("native_synthesis_error_allowance", settings["epsilon"])
                    metrics = count_resources(query, epsilon=allowance, depth_work_limit=0)
                    profile = dict(metrics=metrics, query_metadata=query.metadata,
                        arithmetic=validate_widths(control, query.metadata.get("rank", {}).get("stages", [])))
                    error = query.metadata.get("preparation", {}).get("logical_state_error_bound", 0) + metrics["synthesis_operator_error_bound"]
                    if error > settings["epsilon"]:
                        raise ValueError("Separator control exceeded the range-state error budget")
                    control_cache.save(control, operation, profile, provenance=dict(role="POST_SELECTION_MATCHED_TOPOLOGY_CONTROL"))
                    del query
                operations[operation] = {key: profile["metrics"][key] for key in ("native_gates", "peak_qubits", "component_native_gates")}
            controls[cache_key] = dict(selected_layout=chosen["canonical_layout_identifier"],
                tree_height=control.height, node_count=len(control.nodes), validation=validation["status"],
                operations=operations, role="POST_SELECTION_CONTROL_OUTSIDE_SEARCH_BUDGET")
            del snapshot, control
        control = controls[cache_key]
        for operation in ("point", "range"):
            costs, reference = chosen["operations"][operation], control["operations"][operation]
            rows.append(dict(dataset=dataset, fanout=fanout, candidate_budget=budget,
                builder=report["builder"], operation=operation, learned_nodes=chosen["learned_nodes"],
                selected_gates=costs["native_gates"], selected_qubits=costs["peak_qubits"],
                matched_separator_gates=reference["native_gates"], matched_separator_qubits=reference["peak_qubits"],
                gate_ratio_to_matched_topology=costs["native_gates"] / reference["native_gates"],
                qubit_ratio_to_matched_topology=costs["peak_qubits"] / reference["peak_qubits"]))
        save_controls(output / "matched_topology_controls.json", rows, controls, identity)
        print(dataset, fanout, budget, report["builder"], "matched topology checked", flush=True)
    save_controls(output / "matched_topology_controls.json", rows, controls, identity)
    if args.datasets is None:
        if args.fit_checks:
            complete_budget_comparison(study, args.fit_checks)
        plot_summary(study)
    if args.export is not None:
        if args.datasets is not None:
            raise ValueError("Export requires the complete dataset comparison")
        export_evidence(study, args.export.resolve())
        for check in args.fit_checks:
            destination = args.export.resolve() / "fitting_budget_checks" / check.name
            export_evidence(check.resolve(), destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
