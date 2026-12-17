from collections import Counter
from copy import deepcopy

import pytest

from qnai.counting import count_resources, counting_backend
from qnai.resource_bounds import (ResourceModel, interval, qrom_cost, repeated_probe_break_even,
                                  resource_certificate, stage_fragment, validate_actual)
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from qnli_v3.primitives import Emitter, sparse_qrom
from qnli_v3.resources import native_compile
from qnli_v3 import shared


@pytest.mark.parametrize("address,width,rows", [
    (0, 0, {}), (0, 0, {0: 0}), (0, 3, {0: 5}), (1, 2, {}),
    (1, 2, {0: 0, 1: 0}), (1, 2, {0: 1}), (1, 2, {0: 1, 1: 2}),
    (2, 3, {0: 3, 2: 0, 3: 7}), (3, 4, {1: 8, 4: 15, 7: 3}),
])
def test_closed_qrom_expression_matches_expanded_native_and_inverse(address, width, rows):
    expected = qrom_cost(rows, address, width)
    e = Emitter("expanded_direct_qrom")
    a, target = e.alloc(address), e.alloc(width)
    sparse_qrom(e, a, target, rows)
    _, metrics = native_compile(e.qc, max_gates=None, max_logical_gates=None)
    assert metrics["native_gates"] == expected["native_gates"]
    assert Counter(metrics["compiled_operations"]) == Counter(expected["native_operations"])
    e.uncompute(0)
    _, doubled = native_compile(e.qc, max_gates=None, max_logical_gates=None)
    assert doubled["native_gates"] == 2 * expected["native_gates"]
    assert doubled["t_count"] == 2 * expected["t_count"]


@pytest.mark.parametrize("keys,width", [
    ((), 1), ((0,), 1), ((0, 0, 1), 1), ((0, 1, 1, 3), 2),
    ((0, 1, 4, 10, 11, 30, 32, 63), 6),
    ((0, 2**63, 2**64-1), 64),
])
@pytest.mark.parametrize("learned", [False, True])
def test_compositional_bounds_reconcile_full_independent_query_counts(keys, width, learned):
    records = Records(keys, tuple(range(len(keys))), width, max(0, len(keys).bit_length()))
    config = BuilderConfig(fanouts=(3,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    snapshot = build_snapshot(records, config=config, learned=learned)
    model = ResourceModel(records, epsilon=1e-6)
    bounds = model.analyze(snapshot)
    actual = {"operations": {}}
    for name, build in (("point", build_point), ("range", build_range)):
        with counting_backend():
            query = build(snapshot)
        actual["operations"][name] = count_resources(query, epsilon=query.metadata.get(
            "preparation", {}).get("native_synthesis_error_allowance", 1e-6), depth_work_limit=0)
    validate_actual(bounds, actual)
    assert bounds["objective"]["lower"] == sum(row["native_gates"] for row in actual["operations"].values())
    assert bounds["objective"]["upper"] == bounds["objective"]["lower"]
    assert model.report()["full_candidate_circuits_constructed_for_prediction"] == 0
    for row in bounds["stages"]:
        assert row["native_gates"] == row["nonprobe_native_gates"] + sum(
            probe["complete_stage_native_gates"] for probe in row["probes"])
        assert row["native_gates"] == sum(row["components"].values())


def test_fragment_cache_and_fixed_shell_are_reused_without_full_queries(monkeypatch):
    import qnai.resource_bounds as module
    records = Records((0, 1, 3, 7), key_width=3)
    snapshot = build_snapshot(records, learned=False)
    model = ResourceModel(records, epsilon=snapshot.config.epsilon)
    first = model.analyze(snapshot)
    misses = model.misses
    def unavailable(*args, **kwargs):
        raise AssertionError("The reusable shell or identical stage was rebuilt")
    monkeypatch.setattr(module, "build_point", unavailable)
    monkeypatch.setattr(module, "build_range", unavailable)
    monkeypatch.setattr(module, "stage_fragment", unavailable)
    second = model.analyze(snapshot)
    assert first["certificate_id"] == second["certificate_id"]
    assert model.misses == misses
    assert model.hits == snapshot.height + 1


@pytest.mark.parametrize("learned", [False, True])
def test_stage_fragment_matches_independently_expanded_native_templates(learned):
    records = Records((0, 1, 3), key_width=2)
    snapshot = build_snapshot(records, fanout=3, leaf_capacity=1, precision=0, learned=learned)
    for depth in range(snapshot.height + 1):
        emitter = Emitter("expanded_stage")
        threshold = emitter.alloc(2)
        prefix = emitter.alloc(sum(snapshot.path_widths[:depth]))
        output = emitter.alloc(snapshot.records.q if depth == snapshot.height else snapshot.path_widths[depth])
        control = emitter.alloc(1)
        shared.shared_frontier_rank(emitter, snapshot, depth, threshold, prefix, output, controls=control)
        _, actual = native_compile(emitter.qc, max_gates=None, max_logical_gates=None)
        ledger = stage_fragment(snapshot, depth)
        assert actual["native_gates"] == ledger["native_gates"]
        assert Counter(actual["compiled_operations"]) == Counter(ledger["native_operations"])


def test_a_reduced_local_bucket_can_lose_after_accounting_for_the_extra_stage():
    from qnli_v3.model import LayoutSpec, TreeSpec
    records = Records((0, 1), key_width=1)
    config = BuilderConfig(fanouts=(2,), leaf_capacity=2, epsilon=1e-6)
    parent = build_snapshot(records, config=config, learned=False)
    child = build_snapshot(records, config=config, layout=LayoutSpec(TreeSpec(0, 2, learned=True, precision=0,
        children=(TreeSpec(0, 1, learned=False), TreeSpec(1, 2, learned=False)))))
    model = ResourceModel(records, epsilon=1e-6)
    old, new = model.analyze(parent), model.analyze(child)
    assert new["stages"][0]["plan"]["binary_probe_rounds"] < old["stages"][0]["plan"]["binary_probe_rounds"]
    certificate = resource_certificate(new, old, reference_id=parent.snapshot_hash)
    assert certificate["status"] == "PROVEN_NON_IMPROVEMENT"


@pytest.mark.parametrize("memory,preparation", [
    ({"lookup": "select_swap"}, "compact"), ({"access": "tile"}, "compact"),
    ({"traversal": "full_id"}, "compact"), ({"correction": "count"}, "compact"),
    ({}, "calibrated"), ({"backend": "specialized"}, "compact"),
])
def test_unproved_backend_is_unknown_and_not_free(memory, preparation):
    records = Records((0, 1), key_width=1)
    bounds = ResourceModel(records, epsilon=1e-10, memory=memory,
                           preparation=preparation).analyze(build_snapshot(records))
    assert bounds["status"] == "UNSUPPORTED"
    assert bounds["objective"] == interval(0, None)
    certificate = resource_certificate(bounds, {"objective_native_gates": 100}, reference_id="parent")
    assert certificate["status"] == "UNSUPPORTED"
    assert certificate["feasibility"] == "UNKNOWN_PEAK_QUBITS"


def test_source_identity_change_rejects_fragment_cache(monkeypatch):
    import qnai.crossover as crossover
    records = Records((0, 1), key_width=1)
    model = ResourceModel(records, epsilon=1e-6)
    hashes = crossover.source_hashes()
    hashes["qnai/resource_bounds.py"] = "changed"
    monkeypatch.setattr(crossover, "source_hashes", lambda: hashes)
    with pytest.raises(ValueError, match="identity changed"):
        model.analyze(build_snapshot(records))


def test_a_new_unreviewed_kernel_version_is_unknown_not_automatically_certified(monkeypatch):
    import qnai.resource_bounds as module
    records = Records((0, 1), key_width=1)
    expected = dict(module.PROVED_KERNEL_SOURCES)
    expected["qnli_v3/circuits.py"] = "unreviewed"
    monkeypatch.setattr(module, "PROVED_KERNEL_SOURCES", expected)
    bounds = module.ResourceModel(records, epsilon=1e-10).analyze(build_snapshot(records))
    assert bounds["status"] == "UNSUPPORTED"
    assert bounds["objective"]["upper"] is None


def test_gate_certificate_and_unknown_peak_feasibility_are_separate():
    bounds = dict(status="CERTIFIED_EXACT_GATE_LEDGER", objective=interval(80, 90),
        operations={"point": dict(native_gates=interval(30, 40), peak_qubits=interval(8)),
                    "range": dict(native_gates=interval(50, 50), peak_qubits=interval(12))})
    good = resource_certificate(bounds, {"objective_native_gates": 100},
        reference_id="exact_parent", max_qubits=1000, max_native_gates=60)
    assert good["status"] == "PROVEN_GATE_IMPROVEMENT"
    assert good["savings"] == dict(lower=10, upper=20)
    assert good["feasibility"] == "UNKNOWN_PEAK_QUBITS"
    bad_cap = resource_certificate(bounds, {"objective_native_gates": 100},
        reference_id="exact_parent", max_qubits=10)
    assert bad_cap["status"] == "PROVEN_GATE_IMPROVEMENT"
    assert bad_cap["feasibility"] == "PROVEN_INFEASIBLE"
    equal = resource_certificate(bounds, {"objective_native_gates": 80}, reference_id="tie")
    assert equal["status"] == "PROVEN_NON_IMPROVEMENT"
    unknown = resource_certificate(dict(bounds, objective=interval(0, None)),
                                   {"objective_native_gates": 100}, reference_id="parent")
    assert unknown["status"] == "UNDECIDED"


def test_unsound_interval_fails_loudly():
    records = Records((0, 1), key_width=1)
    snapshot = build_snapshot(records, learned=False)
    bounds = ResourceModel(records, epsilon=snapshot.config.epsilon).analyze(snapshot)
    actual = {"operations": {}}
    for name, build in (("point", build_point), ("range", build_range)):
        with counting_backend():
            query = build(snapshot)
        actual["operations"][name] = count_resources(query, epsilon=query.metadata.get(
            "preparation", {}).get("native_synthesis_error_allowance", snapshot.config.epsilon), depth_work_limit=0)
    validate_actual(bounds, actual)
    corrupted = deepcopy(bounds)
    corrupted["operations"]["point"]["native_gates"]["upper"] -= 1
    with pytest.raises(AssertionError, match="Unsound resource bound"):
        validate_actual(corrupted, actual)


def test_repeated_probe_theorem_accounts_for_new_overhead_and_strict_ties():
    assert repeated_probe_break_even(3, 2, 1000, 30, 100)["guaranteed_saving_lower_bound"] == 840
    assert repeated_probe_break_even(3, 2, 1000, 30, 100)["proven"]
    assert not repeated_probe_break_even(3, 3, 1000, 0, 1)["proven"]
    assert not repeated_probe_break_even(3, 2, 1000, 0, 1000)["proven"]
    assert not repeated_probe_break_even(3, 2, 1000, 0, 1001)["proven"]
