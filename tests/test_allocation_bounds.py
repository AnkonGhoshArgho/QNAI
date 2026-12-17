from copy import deepcopy

import pytest

from qnai.allocation_bounds import replay_allocations
from qnai.resource_bounds import ResourceModel, resource_certificate, validate_actual
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from tests.test_compiled_identity import collision_pair, complete_counts


def test_allocator_replay_accounts_for_pool_reuse_and_fresh_growth():
    trace = dict(events=[dict(op="alloc", width=4), dict(op="free", width=4),
                         dict(op="fresh", width=2), dict(op="alloc", width=4), dict(op="free", width=6)])
    result = replay_allocations(trace, {})
    assert result["circuit_logical_width"] == 6
    assert result["peak_live_qubits"] == 6
    assert result["final_live_qubits"] == 0
    bad = dict(events=[dict(op="stage", depth=0)])
    with pytest.raises(AssertionError, match="leaks"):
        replay_allocations(bad, {0: dict(allocation_events=[dict(op="alloc", width=1)])})


@pytest.mark.parametrize("keys,width", [((), 1), ((0,), 1), ((0, 0, 1, 3), 2),
    ((0, 1, 4, 10, 11, 30, 32, 63), 6), ((0, 2**63, 2**64 - 1), 64)])
def test_full_circuit_width_and_live_peak_match_exact_replay(keys, width):
    records = Records(keys, key_width=width)
    config = BuilderConfig(fanouts=(3,), leaf_capacity=2, precisions=(0,), epsilon=1e-6)
    model = ResourceModel(records, epsilon=1e-6)
    for learned in (False, True):
        snapshot = build_snapshot(records, config=config, learned=learned)
        bounds = model.analyze(snapshot)
        actual = dict(operations=complete_counts(snapshot))
        validate_actual(bounds, actual)
        for name, metrics in actual["operations"].items():
            assert bounds["operations"][name]["peak_qubits"] == dict(
                lower=metrics["peak_qubits"], upper=metrics["peak_qubits"])
            assert bounds["operations"][name]["peak_live_qubits"] == dict(
                lower=metrics["peak_live_qubits"], upper=metrics["peak_live_qubits"])
            if name == "range":
                assert bounds["operations"][name]["allocation"]["fresh_allocation_requests"] >= 2


def test_irregular_retained_paths_and_cap_feasibility_use_per_operation_max():
    for snapshot in collision_pair(True):
        model = ResourceModel(snapshot.records, epsilon=1e-6)
        bounds = model.analyze(snapshot)
        actual = complete_counts(snapshot)
        peak = max(m["peak_qubits"] for m in actual.values())
        certificate = resource_certificate(bounds, None, reference_id=None, max_qubits=peak)
        assert certificate["feasibility"] == "PROVEN_FEASIBLE"
        assert resource_certificate(bounds, None, reference_id=None, max_qubits=peak - 1)["feasibility"] == "PROVEN_INFEASIBLE"
        corrupted = deepcopy(bounds)
        corrupted["operations"]["range"]["peak_qubits"]["upper"] -= 1
        with pytest.raises(AssertionError, match="logical-qubit"):
            validate_actual(corrupted, dict(operations=actual))
