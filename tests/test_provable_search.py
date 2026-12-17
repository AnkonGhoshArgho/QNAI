import math

import pytest
from qiskit import QuantumRegister

from qnai.adaptive_build import select_snapshot
from qnai.crossover import make_workload
from qnli_v3.circuits import build_point, build_range
from qnli_v3.model import Records
from qnli_v3.validation import ideal_range, pack, point_answer, sparse_evolve, state_error


def run(policy, records=None, **overrides):
    records = Records((0, 1, 4, 10, 11, 30, 32, 63), key_width=6) if records is None else records
    args = dict(fanout=4, leaf_capacity=2, precision=0, epsilon=1e-6,
        candidate_limit=16, model_fit_limit=10000, refinement_steps=1,
        max_qubits=10000, max_native_gates=0, workload=make_workload(records, 8, 43),
        search_policy=policy)
    args.update(overrides)
    return select_snapshot(records, **args)


def test_initial_coverage_matches_diverse_and_the_new_policy_is_opt_in():
    _, old = run("diverse")
    _, new = run("provable")
    assert [row["canonical_layout_identifier"] for row in old["candidates"][:7]] == [
        row["canonical_layout_identifier"] for row in new["candidates"][:7]]
    assert len(old["candidates"]) == len(new["candidates"]) == 16
    assert old["policy"] == new["policy"]
    assert new["search"]["false_certifications"] == 0
    assert new["search"]["bound_validations"] == 16
    assert new["search"]["resource_model"]["full_candidate_circuits_constructed_for_prediction"] == 0
    certified = [row for row in new["search"]["proposals"] if row["certification_status"] == "PASS"]
    assert len(certified) > len(new["candidates"])
    assert any(row["resource_certificate"]["status"] == "PROVEN_GATE_IMPROVEMENT" for row in certified)
    assert any(row["evaluation_status"] != "COMPLETE_CIRCUIT_COSTED" for row in certified)
    selected = next(row for row in new["candidates"] if row["canonical_layout_identifier"] == new["selected_layout"])
    assert selected["objective_native_gates"] <= new["candidates"][0]["objective_native_gates"]
    assert any(row.get("scheduling_reason") == "RESERVED_STRUCTURAL_EXPLORATION" for row in certified)


def test_predictions_are_completed_before_any_full_candidate_evaluation(monkeypatch):
    import qnai.adaptive_build as adaptive
    import qnai.resource_bounds as bounds
    events = []
    original_analyze, original_count = bounds.ResourceModel.analyze, adaptive.count_resources
    def analyze(self, snapshot):
        result = original_analyze(self, snapshot)
        events.append(("prediction", snapshot.snapshot_hash))
        return result
    def count(query, **kwargs):
        identity = query.metadata["snapshot_hash"]
        assert ("prediction", identity) in events
        events.append(("full", identity))
        return original_count(query, **kwargs)
    monkeypatch.setattr(bounds.ResourceModel, "analyze", analyze)
    monkeypatch.setattr(adaptive, "count_resources", count)
    _, report = run("provable", candidate_limit=8)
    assert report["search"]["evaluation_count"] == 8
    assert len([row for row in events if row[0] == "full"]) == 16


def test_zero_bound_budget_keeps_uncertain_candidates_and_fallback():
    _, report = run("provable", candidate_limit=8, bound_analysis_limit=0)
    assert len(report["candidates"]) == 8
    assert report["search"]["resource_model"]["analyses"] == 0
    assert report["search"]["false_certifications"] == 0
    certified = [row for row in report["search"]["proposals"] if row["certification_status"] == "PASS"]
    assert all(row["resource_certificate"]["status"] == "UNDECIDED" for row in certified)
    assert all(row["bound_validation"] == "NOT_CERTIFIED" for row in certified
               if row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED")


def test_deterministic_costs_certificates_and_capped_work():
    first_snapshot, first = run("provable", candidate_limit=8, proposal_limit=24, lookahead=4)
    second_snapshot, second = run("provable", candidate_limit=8, proposal_limit=24, lookahead=4)
    assert first_snapshot.to_dict() == second_snapshot.to_dict()
    assert first["candidates"] == second["candidates"]
    assert first["search"]["proposal_count"] <= 24
    a = [row["prediction"].get("certificate_id") for row in first["search"]["proposals"] if "prediction" in row]
    b = [row["prediction"].get("certificate_id") for row in second["search"]["proposals"] if "prediction" in row]
    assert a == b


def test_fitting_limit_preserves_separator_without_forcing_models():
    _, report = run("provable", candidate_limit=8, model_fit_limit=1)
    assert report["search"]["model_fit_evaluations"] <= 1
    assert any(row.get("reason") == "MODEL_FIT_WORK_LIMIT" for row in report["search"]["proposals"])
    assert report["candidates"][0]["learned_nodes"] == 0
    assert report["search"]["false_certifications"] == 0


def test_separator_only_search_records_actual_effective_budget():
    snapshot, report = run("provable", learned_allowed=False)
    assert all(node.model is None for node in snapshot.nodes)
    assert all(row["learned_nodes"] == 0 for row in report["candidates"])
    assert len(report["candidates"]) <= 16
    assert report["search"]["evaluation_count"] == len(report["candidates"])
    assert report["search"]["learned_allowed"] is False


@pytest.mark.parametrize("limits", [{"max_qubits": 1}, {"max_native_gates": 1}])
def test_gate_certificate_does_not_override_resource_caps(limits):
    with pytest.raises(ValueError, match="No certified adaptive candidate"):
        run("provable", candidate_limit=4, **limits)


@pytest.mark.parametrize("keys", [(), (0,), (0, 0, 1, 3)])
def test_empty_duplicate_and_boundary_contracts_remain_exact(keys):
    records = Records(keys, key_width=2)
    snapshot, report = run("provable", records, candidate_limit=8)
    for threshold in range(8):
        expected = sum(key < threshold for key in keys) if threshold <= 4 else 0
        assert snapshot.rank(threshold) == expected
    assert report["search"]["false_certifications"] == 0


def test_selected_circuits_preserve_reference_entanglement_arbitrary_targets_and_range_phase():
    records = Records((0, 1, 1, 3), (3, 2, 1, 0), 2, 2)
    snapshot, report = run("provable", records, candidate_limit=4, epsilon=1e-10)
    for build in (build_point, build_range):
        query = build(snapshot)
        reference = QuantumRegister(1, "external_reference")
        query.circuit.add_register(reference)
        ref_bit = query.circuit.num_qubits - 1
        initial, expected = {}, {}
        if build is build_point:
            for x, output, ref, amplitude in ((0, 3, 0, 0.6), (2, 1, 1, 0.8j)):
                source = pack(query.registers["query"], x) | pack(query.registers["answer"], output) | ref << ref_bit
                target = pack(query.registers["query"], x) | pack(query.registers["answer"],
                    output ^ point_answer(records, x)) | ref << ref_bit
                initial[source], expected[target] = amplitude, amplitude
        else:
            for a, b, ref, amplitude in ((1, 1, 0, 0.5), (3, 2, 1, 0.5j), (0, 3, 1, math.sqrt(0.5))):
                source = pack(query.registers["lower"], a) | pack(query.registers["upper"], b) | ref << ref_bit
                initial[source] = amplitude
                for target, weight in ideal_range(query, snapshot, a, b).items():
                    expected[target | ref << ref_bit] = amplitude * weight
        assert state_error(sparse_evolve(query.circuit, initial, timeout=120), expected) < 1e-10
