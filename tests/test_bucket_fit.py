import bisect

import pytest

from qnai.bucket_fit import coefficient_constraints, fixed_slope_intercept, fit_bucket
from qnai.certified_search import with_models
from qnai.resource_bounds import ResourceModel, validate_actual
from qnli_v3.model import BuilderConfig, Records, build_snapshot
from tests.test_compiled_identity import complete_counts


@pytest.mark.parametrize("table,owned", [((0,), (0, 7)), ((0, 0, 3), (0, 7)),
    ((0, 1, 3), (1, 5)), ((0, 2, 4, 7), (0, 7)), ((1, 2, 3, 4), (0, 7))])
def test_integer_constraint_characterization_matches_exhaustive_clipped_predictions(table, owned):
    for fractional in range(3):
        for error_low in range(-2, 3):
            for width in range(3):
                error_high = error_low + width
                constraints = coefficient_constraints(table, owned, fractional, error_low, error_high)
                for a in range(1, 5):
                    for b in range(-8, 9):
                        expected = all(error_low <= bisect.bisect_left(table, t) -
                            min(len(table), max(0, (a * t + b) // (1 << fractional))) <= error_high
                            for t in range(owned[0], owned[1] + 1))
                        if constraints["status"] == "INFEASIBLE":
                            assert not expected
                            continue
                        low, high = fixed_slope_intercept(constraints, a)
                        accepted = (low is None or b >= low) and (high is None or b <= high)
                        assert accepted == expected
                        if expected:
                            assert a >= constraints["a_low"]
                            assert constraints["a_high"] is None or a <= constraints["a_high"]


def test_exact_negative_intercept_fit_uses_low_precision_without_underflow():
    result = fit_bucket((1, 2, 3, 4), (0, 7), 3, 0)
    assert result["status"] == "CERTIFIED_MODELS"
    assert any((m.A, m.B, m.f) == (1, -1, 0) for m in result["candidates"])
    for model in result["candidates"]:
        assert model.A > 0
        assert model.e_low == model.e_high
        assert model.certify((1, 2, 3, 4))


def test_relaxed_pair_budget_never_promotes_unverified_models():
    table = (0, 0, 2, 7, 9, 10, 11)
    result = fit_bucket(table, (0, 15), 4, 2, pair_limit=1)
    assert result["relaxed_intervals"] > 0
    for model in result["candidates"]:
        assert all(model.e_low <= bisect.bisect_left(table, x) - model.predict(x) <= model.e_high
                   for x in range(16))
        assert model.e_high - model.e_low <= 3


@pytest.mark.parametrize("table,owned", [((), (0, 7)), ((1,), (4, 3)), ((7, 7), (0, 0))])
def test_no_constant_domain_is_reported_as_successful_learned_prediction(table, owned):
    result = fit_bucket(table, owned, 3, 1)
    assert result["candidates"] == []
    assert result["status"] == "NO_LEARNED_DOMAIN"


def test_native_key_boundaries_and_snapshot_replay_remain_exact():
    for keys, width in (((0, 1, 1, 3), 2), ((0, 2**63, 2**64 - 1), 64)):
        records = Records(keys, key_width=width)
        base = build_snapshot(records, config=BuilderConfig(fanouts=(3,), leaf_capacity=16,
            precisions=(0,), epsilon=1e-6), learned=False)
        fitted = fit_bucket(base.root.table, base.root.owned, width, 1)
        for model in fitted["candidates"][:2]:
            changed = with_models(base, {(): model}, family="bucket")
            bounds = ResourceModel(records, epsilon=1e-6).analyze(changed)
            validate_actual(bounds, dict(operations=complete_counts(changed)))
            for threshold in (0, *keys, (1 << width) - 1, 1 << width, (1 << width) + 1):
                assert changed.rank(threshold) == base.rank(threshold)


def test_bucket_predictor_preserves_reference_entanglement_xor_and_range_phase():
    import math
    from qiskit import QuantumRegister
    from qnli_v3.circuits import build_point, build_range
    from tests.test_provable_search import pack, point_answer, ideal_range, sparse_evolve, state_error
    records = Records((0, 1, 1, 3), (3, 2, 1, 0), 2, 2)
    base = build_snapshot(records, config=BuilderConfig(fanouts=(3,), leaf_capacity=16,
        precisions=(0,), epsilon=1e-10), learned=False)
    models = fit_bucket(base.root.table, base.root.owned, 2, 1)["candidates"]
    assert models
    snapshot = with_models(base, {(): models[0]}, family="bucket")
    for build in (build_point, build_range):
        query = build(snapshot)
        query.circuit.add_register(QuantumRegister(1, "external_reference"))
        reference = query.circuit.num_qubits - 1
        initial, expected = {}, {}
        if build is build_point:
            for key, output, ref, amplitude in ((0, 3, 0, 0.6), (2, 1, 1, 0.8j)):
                source = pack(query.registers["query"], key) | pack(query.registers["answer"], output) | ref << reference
                target = pack(query.registers["query"], key) | pack(query.registers["answer"],
                    output ^ point_answer(records, key)) | ref << reference
                initial[source], expected[target] = amplitude, amplitude
        else:
            for lower, upper, ref, amplitude in ((1, 1, 0, 0.5), (3, 2, 1, 0.5j), (0, 3, 1, math.sqrt(0.5))):
                source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper) | ref << reference
                initial[source] = amplitude
                for target, weight in ideal_range(query, snapshot, lower, upper).items():
                    expected[target | ref << reference] = amplitude * weight
        assert state_error(sparse_evolve(query.circuit, initial, timeout=120), expected) < 1e-10
