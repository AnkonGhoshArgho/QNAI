import bisect

import pytest

from qnai.adaptive_build import select_snapshot
from qnai.crossover import make_workload, ratio_rows
from qnli_v3.model import Records


@pytest.mark.parametrize("keys", [(0,), (2, 2, 2, 2, 2), (0, 1, 2, 3, 8, 9, 14, 15)])
def test_selection_counts_complete_candidates_and_retains_fallback(keys):
    records = Records(keys, key_width=4)
    snapshot, report = select_snapshot(records, fanout=2, leaf_capacity=2, precision=0,
        epsilon=1e-6, candidate_limit=5, model_fit_limit=1000, refinement_steps=1,
        max_qubits=10000, max_native_gates=0, workload=make_workload(records, 8, 43))
    for threshold in range(17):
        assert snapshot.rank(threshold) == bisect.bisect_left(keys, threshold)
    feasible = [row for row in report["candidates"] if row["status"] == "FEASIBLE"]
    selected = next(row for row in feasible if row["canonical_layout_identifier"] == report["selected_layout"])
    assert selected["objective_native_gates"] == min(row["objective_native_gates"] for row in feasible)
    assert len(report["candidates"]) <= 5
    assert report["candidates"][0]["learned_nodes"] == 0
    assert all(set(row["operations"]) == {"point", "range"} for row in feasible)


def test_fit_budget_exhaustion_preserves_exact_separator():
    records = Records(tuple(range(16)), key_width=4)
    snapshot, report = select_snapshot(records, fanout=2, leaf_capacity=2, precision=0,
        epsilon=1e-6, candidate_limit=1, model_fit_limit=1, refinement_steps=0,
        max_qubits=10000, max_native_gates=0, workload=make_workload(records, 8, 43))
    assert report["selected_is_separator"]
    assert snapshot.height == report["baseline_height"]


def test_adaptive_ratio_accepts_changed_topology_only_with_same_policy():
    common = dict(dataset="books", replicate=0, fanout=4, n=16, operation="point",
                  records_fingerprint="records", workload_fingerprint="workload",
                  memory_backend={}, payload_width=1, key_width=4, application_epsilon=1e-6,
                  status="COUNTED_VALIDATED", layout_policy="adaptive",
                  metrics=dict(native_gates=100, peak_qubits=20))
    baseline = dict(common, architecture="separator", topology_fingerprint="deep", tree_height=3)
    learned = dict(common, architecture="learned", topology_fingerprint="shallow", tree_height=1)
    row = ratio_rows([baseline, learned])[0]
    assert row["separator_tree_height"] == 3
    assert row["selected_tree_height"] == 1
    with pytest.raises(ValueError, match="unmatched"):
        ratio_rows([baseline, dict(learned, layout_policy="fixed")])
