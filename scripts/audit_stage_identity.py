import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from qnai.counting import counting_backend, count_resources
from qnai.crossover import source_hashes
from qnai.resource_bounds import ResourceModel, stage_fragment, validate_actual
from qnai.resource_refinement import stage_plan
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import Records, BuilderConfig, TreeSpec, LayoutSpec, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3.resources import _ccx_template, native_compile
from qnli_v3.shared import _prefix_value, shared_frontier_rank


def snapshots():
    def leaf(a, b):
        return TreeSpec(a, b, learned=False)
    def internal(a, b, *children):
        return TreeSpec(a, b, tuple(children), learned=False)
    i0 = internal(0, 2, leaf(0, 1), leaf(1, 2))
    i1 = internal(2, 4, leaf(2, 3), leaf(3, 4))
    roots = (internal(0, 8, internal(0, 4, i0, i1), leaf(4, 5), leaf(5, 6), leaf(6, 8)),
             internal(0, 8, internal(0, 6, i0, i1, leaf(4, 5), leaf(5, 6)), leaf(6, 8)))
    records = Records(tuple(range(8)), key_width=4)
    config = BuilderConfig(fanouts=(4,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    return tuple(build_snapshot(records, config=config, layout=LayoutSpec(root, name=name))
                 for root, name in zip(roots, "AB"))


def audit():
    trees = snapshots()
    rows = []
    for snapshot in trees:
        plan = stage_plan(snapshot, 2)
        operations = {}
        for name, build in (("point", build_point), ("range", build_range)):
            with counting_backend():
                query = build(snapshot)
            operations[name] = count_resources(query, epsilon=query.metadata.get("preparation", {}).get(
                "native_synthesis_error_allowance", 1e-6), depth_work_limit=0)
        emitter = Emitter("expanded_identity_regression")
        threshold, prefix, result, controls = emitter.alloc(4), emitter.alloc(3), emitter.alloc(1), emitter.alloc(1)
        shared_frontier_rank(emitter, snapshot, 2, threshold, prefix, result, controls=controls)
        _, native = native_compile(emitter.qc, max_gates=None, max_logical_gates=None)
        fragment = stage_fragment(snapshot, 2)
        assert native["native_gates"] == fragment["native_gates"]
        assert Counter(native["compiled_operations"]) == Counter(fragment["native_operations"])
        selectors = {}
        tau = sum(_ccx_template().count_ops().values())
        for event in getattr(emitter, "memory_events", []):
            selectors.setdefault(event["category"], event["selector_x"] + event["selector_cx"] +
                                 tau * event["selector_ccx"])
        rows.append(dict(path_widths=snapshot.path_widths, stage_id=plan["stage_id"],
            addresses=[_prefix_value(digits, snapshot.path_widths) for digits, node in snapshot.frontier(2)
                       if not node.is_leaf], stage_native_gates=fragment["native_gates"],
            selector_native_gates_per_access=selectors, operations=operations,
            expanded_stage_native_histogram=dict(native["compiled_operations"])))
    orders = []
    mismatches = []
    for order in ((0, 1), (1, 0)):
        model = ResourceModel(trees[0].records, epsilon=1e-6)
        predictions = []
        for i in order:
            bound = model.analyze(trees[i])
            try:
                validate_actual(bound, dict(operations=rows[i]["operations"]))
            except AssertionError as error:
                mismatches.append(dict(order=list(order), tree=i, reason=str(error)))
            predictions.append(bound["objective"])
        before = model.report()
        repeated = model.analyze(trees[order[0]])
        assert repeated["objective"] == predictions[0]
        orders.append(dict(order=order, predictions=predictions, before_repeat=before, after_repeat=model.report()))
    return dict(status="PASS" if not mismatches and rows[0]["stage_id"] != rows[1]["stage_id"] else "FAIL",
        scope="Constructed correctness counterexample; not performance evidence", rows=rows,
        insertion_orders=orders, validation_mismatches=mismatches,
        stage_difference=rows[0]["stage_native_gates"] - rows[1]["stage_native_gates"],
        source_hashes=source_hashes(), git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(status=result["status"], stage_difference=result["stage_difference"],
                         mismatch_count=len(result["validation_mismatches"]))))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
