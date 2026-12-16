import bisect
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import pytest

from qnli_v3.construction import propose_candidates
from qnli_v3.model import BuilderConfig, Records, Snapshot, build_snapshot, fit_predictor, plateau_points, predictor_diagnostics, resolve_precision
from qnli_v3.primitives import emission_limits
from qnli_v3.circuits import build_point
from qnli_v3.validation import pack, permutation, point_answer


ROOT = Path(__file__).resolve().parents[1]
REAL_CASES = sorted((ROOT / "results/real_release").glob("*/records.json"))


def exact_reference(table, owned):
    points = plateau_points(table, owned)
    if not points:
        return Fraction(0), Fraction(0)
    mean_x = Fraction(sum(points), len(points))
    ranks = [bisect.bisect_left(table, x) for x in points]
    mean_y = Fraction(sum(ranks), len(points))
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(points, ranks))
    variance = sum((x - mean_x) ** 2 for x in points)
    slope = max(Fraction(0), covariance / variance) if variance else Fraction(0)
    return slope, mean_y - slope * mean_x


@pytest.mark.parametrize("path", REAL_CASES, ids=lambda p: p.parent.name)
def test_real_native_keys_retain_every_positive_fitted_slope(path):
    records = Records.from_dict(json.loads(path.read_text()))
    old = build_snapshot(records, fanout=2, leaf_capacity=4, precision=0, precision_policy="fixed")
    new = build_snapshot(records, fanout=2, leaf_capacity=4, precision=0)
    assert old.records == new.records == records
    assert [(n.start, n.end) for n in old.nodes] == [(n.start, n.end) for n in new.nodes]
    assert predictor_diagnostics(old)["slope_underflows"] > 0
    diagnostics = predictor_diagnostics(new)
    assert diagnostics["slope_underflows"] == 0
    assert diagnostics["nonzero_quantized_slopes"] == diagnostics["positive_exact_slopes"]
    assert new.config.precision_policy == "auto"
    assert Snapshot.from_dict(new.to_dict()) == new
    queries = {0, 1 << records.key_width}
    for key in records.keys:
        queries.update((max(0, key - 1), key, min(1 << records.key_width, key + 1)))
    queries.update((a + b) // 2 for a, b in zip(records.keys, records.keys[1:]))
    for threshold in queries:
        assert new.rank(threshold) == bisect.bisect_left(records.keys, threshold)
    for node in new.nodes:
        model = node.model
        slope, intercept = exact_reference(node.table, node.owned)
        for endpoint in node.owned:
            actual = Fraction(model.A * endpoint + model.B, 1 << model.f)
            assert abs(actual - (slope * endpoint + intercept)) <= Fraction(1, 4)


@pytest.mark.parametrize("width", [1, 3, 16, 32, 64, 128])
def test_auto_precision_bounds_quantization_error_and_preserves_exact_access(width):
    limit = (1 << width) - 1
    table = tuple(sorted({0, limit // 3, limit // 2, limit}))
    model = fit_predictor(table, (0, limit), 0, precision_policy="auto")
    slope, intercept = exact_reference(table, model.owned)
    assert slope > 0 and model.A > 0
    for x in (0, limit):
        assert abs(Fraction(model.A * x + model.B, 1 << model.f) - slope * x - intercept) <= Fraction(1, 4)
    for threshold in sorted({0, limit, *(x for key in table for x in (max(0, key - 1), key, min(limit, key + 1)))}):
        assert model.correct(table, threshold) == bisect.bisect_left(table, threshold)


def test_positive_halfway_slope_is_rescued_without_changing_ties_to_even():
    slope = Fraction(1, 1 << 100)
    precision = resolve_precision((0,), (0, 1), 0, slope=slope)
    assert precision == 100
    assert slope * (1 << precision) == 1


def test_genuine_constant_and_unreachable_fits_are_not_given_fabricated_slopes():
    constant = fit_predictor((5, 9), (0, 4), 0, precision_policy="auto")
    unreachable = fit_predictor((5, 9), (8, 7), 0, precision_policy="auto")
    assert constant.A == unreachable.A == 0
    assert constant.certify((5, 9)) and unreachable.certify((5, 9))
    snapshot = build_snapshot(Records((0, 0, 1, 1), key_width=1), fanout=2, leaf_capacity=1, precision=0)
    diagnostics = predictor_diagnostics(snapshot)
    assert diagnostics["slope_underflows"] == 0
    assert any(row["constant_exact_fit"] and row["A"] == 0 for row in diagnostics["nodes"])


def test_automatic_precision_can_be_frozen_and_rejects_reintroduced_zero_slope():
    snapshot = build_snapshot(Records((1, 3), key_width=2), precision=0)
    value = snapshot.to_dict()
    replacement = fit_predictor((1, 3), (0, 3), snapshot.root.model.f, precision_policy="fixed")
    replacement = replace(replacement, A=0, B=0, e_low=0, e_high=1)
    assert replacement.certify((1, 3))
    value["root"]["model"] = replacement.to_dict()
    payload = {k: v for k, v in value.items() if k != "snapshot_hash"}
    value["snapshot_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="positive fitted slope"):
        Snapshot.from_dict(value)


def test_legacy_config_and_snapshots_keep_fixed_precision_semantics():
    raw = BuilderConfig(precisions=(0,), precision_policy="fixed").to_dict()
    assert "precision_policy" not in raw
    restored = BuilderConfig.from_dict(raw)
    assert restored.precision_policy == "fixed"
    snapshot = build_snapshot(Records((0, 1 << 31), key_width=32), config=restored)
    assert snapshot.root.model.f == 0 and snapshot.root.model.A == 0
    assert Snapshot.from_dict(snapshot.to_dict()) == snapshot
    assert BuilderConfig().precision_policy == "auto"


def test_first_learned_seed_and_refinement_use_the_automatic_policy():
    records = Records.from_dict(json.loads(REAL_CASES[0].read_text()))
    specs, report = propose_candidates(records, precisions=(0, 8), fanouts=(2,),
        leaf_capacities=(4,), auto_tiles=False, corrections=("binary",), max_layouts=2, max_proposals=12)
    first = next(spec for spec in specs if spec.learned)
    from qnli_v3.model import LayoutSpec
    snapshot = build_snapshot(records, config=BuilderConfig(precisions=first.precisions,
        precision_policy=first.precision_policy), layout=LayoutSpec.from_dict(first.layout))
    assert predictor_diagnostics(snapshot)["slope_underflows"] == 0
    assert report["precision_policy"] == "auto"


def test_corrected_positive_slope_executes_inside_the_reversible_point_circuit():
    records = Records((0, 127, 255), (1, 2, 3), 8, 2)
    snapshot = build_snapshot(records, precision=0)
    assert snapshot.root.model.A > 0
    with emission_limits(max_qubits=400, max_gates=200000):
        query = build_point(snapshot)
    for key in (0, 1, 126, 127, 128, 254, 255):
        for answer in (0, (1 << len(query.registers["answer"])) - 1):
            source = pack(query.registers["query"], key) | pack(query.registers["answer"], answer)
            expected = pack(query.registers["query"], key) | pack(query.registers["answer"], answer ^ point_answer(records, key))
            assert permutation(query.circuit, source) == expected
            assert permutation(query.circuit.inverse(), expected) == source
