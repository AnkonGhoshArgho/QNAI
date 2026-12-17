from dataclasses import replace

import pytest

from qnai.adaptive_build import select_snapshot
from qnai.certified_search import candidate_identity, with_models
from qnai.crossover import make_workload
from qnli_v3.model import Records, Snapshot, build_snapshot, fit_predictor


def select(records, **options):
    settings = dict(fanout=3, leaf_capacity=2, precision=0, epsilon=1e-6,
        candidate_limit=8, model_fit_limit=100000, refinement_steps=3,
        max_qubits=10000, max_native_gates=0, workload=make_workload(records, 16, 43),
        search_policy="certified-learned", proposal_limit=80, bound_analysis_limit=80)
    settings.update(options)
    return select_snapshot(records, **settings)


def test_model_intervention_roundtrips_and_changes_canonical_frozen_identity():
    records = Records((0, 1, 1, 3, 7), key_width=3)
    base = build_snapshot(records, learned=False)
    model = fit_predictor(base.root.table, base.root.owned, 0, precision_policy="auto")
    changed = with_models(base, {(): model})
    assert candidate_identity(changed) != candidate_identity(base)
    assert Snapshot.from_dict(changed.to_dict()).to_dict() == changed.to_dict()
    assert changed.root.children == base.root.children
    for threshold in range(1 << (records.key_width + 1)):
        assert changed.rank(threshold) == base.rank(threshold)
    with pytest.raises(ValueError, match="certification"):
        with_models(base, {(): replace(model, e_low=model.e_low - 1)})


@pytest.mark.parametrize("fitter", ["regression", "bucket"])
def test_separator_phase_reserves_learned_interventions_and_refreshes_parents(fitter):
    records = Records(tuple(range(0, 48, 4)), key_width=6)
    snapshot, report = select(records, fitter_mode=fitter)
    search = report["search"]
    assert len(report["candidates"]) <= 8
    assert search["separator_phase_evaluations"] <= 4
    assert search["bound_validations"] == len(report["candidates"])
    assert search["false_certifications"] == 0
    assert search["model_fit_evaluations"] <= 100000
    assert search["proposal_count"] <= 80
    learned = [r for r in search["proposals"] if r.get("learned_nodes") and
               r["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED"]
    assert learned
    assert any(r["phase"] == "learned_optimization" for r in learned)
    assert search["best_analyzed_learned"] is not None
    assert search["best_feasible_evaluated_learned"] is not None
    generations = search["parent_generations"]
    if len(generations) > 1:
        assert any(r["canonical_layout_identifier"] in generation["parents"]
                   for r in learned for generation in generations[1:])
    baseline = report["candidates"][0]
    selected = next(r for r in report["candidates"] if r["canonical_layout_identifier"] == report["selected_layout"])
    assert selected["objective_native_gates"] <= baseline["objective_native_gates"]


def test_fixed_topology_and_equal_post_parent_exact_controls_preserve_budget():
    records = Records(tuple(range(0, 48, 4)), key_width=6)
    parent, _ = select(records, learned_allowed=False)
    snapshot, report = select(records, initial_snapshot=parent, fixed_topology=True,
                              separator_budget=1, candidate_limit=5)
    spans = lambda s: [(n.prefix, n.span, n.owned) for n in s.nodes]
    assert spans(snapshot) == spans(parent)
    assert len(report["candidates"]) <= 5
    assert report["search"]["separator_phase_evaluations"] == 1
    exact, control = select(records, initial_snapshot=parent, learned_allowed=False,
                            separator_budget=1, candidate_limit=5)
    assert all(n.model is None for n in exact.nodes)
    assert len(control["candidates"]) <= 5


def test_zero_analysis_budget_never_labels_unknown_as_a_validated_bound():
    records = Records((0, 1, 1, 3), key_width=2)
    snapshot, report = select(records, candidate_limit=4, bound_analysis_limit=0)
    assert report["search"]["bound_validations"] == 0
    for row in report["search"]["proposals"]:
        if row["evaluation_status"] == "COMPLETE_CIRCUIT_COSTED":
            assert row["bound_validation"] == "NOT_CERTIFIED"
            assert row["prediction"]["objective"]["upper"] is None


@pytest.mark.parametrize("keys", [(), (0,), (0, 0, 0), (0, 1, 7)])
def test_certified_search_corners_keep_exact_threshold_contract(keys):
    records = Records(keys, key_width=3)
    snapshot, _ = select(records, candidate_limit=4, refinement_steps=2)
    import bisect
    for value in range(8):
        assert snapshot.rank(value) == bisect.bisect_left(keys, value)
