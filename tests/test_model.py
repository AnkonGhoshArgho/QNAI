import bisect
import copy
import hashlib
import itertools
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from qnli_v3.model import BuilderConfig, Predictor, Records, Snapshot, build_snapshot, fit_predictor, round_ties_even


class ModelTests(unittest.TestCase):
    def test_exhaustive_tiny_rank_and_certificates(self):
        for size in range(6):
            for keys in itertools.combinations_with_replacement(range(4), size):
                records = Records(keys, key_width=2)
                for fanout, capacity, precision in itertools.product((2, 3), (1, 2), (0, 5)):
                    snapshot = build_snapshot(records, fanout, capacity, precision)
                    for threshold in range(8):
                        actual, path = snapshot.rank_with_path(threshold)
                        expected = bisect.bisect_left(keys, threshold) if threshold <= 4 else 0
                        self.assertEqual(actual, expected)
                        self.assertEqual(len(path), snapshot.height)
                        if threshold >= 4:
                            self.assertEqual(path, (0,) * snapshot.height)
                        for digit, width in zip(path, snapshot.path_widths):
                            self.assertLess(digit, 1 << width)
                    for node in snapshot.nodes:
                        self.assertTrue(node.model.certify(node.table))
                        lower, upper = node.owned
                        if lower <= upper:
                            errors = [bisect.bisect_left(node.table, t) - node.model.predict(t) for t in range(lower, upper + 1)]
                            self.assertEqual((node.model.e_low, node.model.e_high), (min(errors), max(errors)))
                            for t in range(lower, upper + 1):
                                self.assertEqual(node.local_rank(t), bisect.bisect_left(node.table, t))

    def test_early_leaves_non_power_fanouts_and_unreachable_spans(self):
        snapshot = build_snapshot(Records(tuple(range(7)), key_width=3), fanout=3, leaf_capacity=2)
        self.assertEqual(snapshot.height, 2)
        self.assertEqual(snapshot.path_widths, (2, 2))
        frontier = dict(snapshot.frontier(2))
        self.assertIn((0, 0), frontier)
        self.assertEqual(frontier[(0, 0)].prefix, (0,))
        self.assertNotIn((0, 1), frontier)
        self.assertNotIn((3, 0), frontier)
        duplicates = build_snapshot(Records((1,) * 20, key_width=2), fanout=3, leaf_capacity=2)
        unreachable = [node for node in duplicates.nodes if node.owned[0] > node.owned[1]]
        self.assertTrue(unreachable)
        self.assertEqual(sum(node.size for node in duplicates.nodes if node.is_leaf), 20)
        for threshold in range(5):
            self.assertEqual(duplicates.rank(threshold), bisect.bisect_left(duplicates.records.keys, threshold))

    def test_64_bit_boundaries_and_exact_large_precision(self):
        maximum = (1 << 64) - 1
        keys = (0, 1, (1 << 53) - 1, 1 << 53, (1 << 53) + 1, maximum - 1, maximum, maximum)
        records = Records(keys, tuple(range(len(keys))), 64, 3)
        config = BuilderConfig(fanouts=(3, 5), leaf_capacity=1, precisions=(0, 13, 80), tile_sizes=(1, 3, 37), epsilon=1e-7)
        snapshot = build_snapshot(records, config=config)
        thresholds = {0, 1 << 64, (1 << 65) - 1}
        for key in keys:
            thresholds.update(value for value in (key - 1, key, key + 1) if value >= 0)
        for threshold in thresholds:
            expected = bisect.bisect_left(keys, threshold) if threshold <= 1 << 64 else 0
            self.assertEqual(snapshot.rank(threshold), expected)
        for node in snapshot.nodes:
            bits = node.model.numerator_width(64)
            for threshold in (0, maximum):
                numerator = node.model.A * threshold + node.model.B
                self.assertGreaterEqual(numerator, -(1 << (bits - 1)))
                self.assertLess(numerator, 1 << (bits - 1))

    def test_signed_floor_and_ties_even(self):
        predictor = Predictor(0, -1, 8, 0, 3, 3, (0, 15))
        self.assertEqual(predictor.predict(0), 0)
        negative_floor = Predictor(1, -1, 3, 0, 0, 100, (0, 100))
        self.assertEqual(negative_floor.predict(0), 0)
        self.assertEqual(negative_floor.predict(8), 0)
        self.assertEqual(negative_floor.predict(9), 1)
        for value, expected in ((Fraction(1, 2), 0), (Fraction(3, 2), 2), (Fraction(5, 2), 2), (Fraction(-1, 2), 0), (Fraction(-3, 2), -2), (Fraction(-5, 2), -2)):
            self.assertEqual(round_ties_even(value), expected)

    def test_missing_gap_and_zero_window(self):
        model = fit_predictor((1, 10, 11), (0, 15), 16)
        self.assertTrue(model.certify((1, 10, 11)))
        for threshold in range(16):
            lower, upper = model.bounds(threshold)
            expected = bisect.bisect_left((1, 10, 11), threshold)
            self.assertLessEqual(lower, expected)
            self.assertGreaterEqual(upper, expected)
            self.assertEqual(model.correct((1, 10, 11), threshold), expected)
        zero_window = Predictor(0, 0, 0, 3, 3, 3, (12, 15))
        self.assertTrue(zero_window.certify((1, 10, 11)))
        self.assertEqual(zero_window.bounds(12), (3, 3))
        self.assertEqual(zero_window.correct((1, 10, 11), 12), 3)
        self.assertFalse(Predictor(model.A, model.B, model.f, 0, 0, 3, (0, 15)).certify((1, 10, 11)))

    def test_separator_variant(self):
        keys = (0, 0, 2, 2, 2, 7)
        snapshot = build_snapshot(Records(keys, key_width=3), fanout=3, leaf_capacity=1, learned=False)
        self.assertTrue(all(node.model is None for node in snapshot.nodes))
        for threshold in range(16):
            self.assertEqual(snapshot.rank(threshold), bisect.bisect_left(keys, threshold) if threshold <= 8 else 0)

    def test_window_budget_rejects_without_truncation(self):
        records = Records((1, 3), key_width=2)
        unconstrained = build_snapshot(records, precision=0)
        self.assertGreater(unconstrained.root.max_window, 1)
        with self.assertRaisesRegex(ValueError, "not truncated"):
            build_snapshot(records, config=BuilderConfig(precisions=(0,), max_window=1))
        accepted = build_snapshot(records, config=BuilderConfig(precisions=(0,), max_window=3))
        for threshold in range(5):
            self.assertEqual(accepted.rank(threshold), bisect.bisect_left(records.keys, threshold))
        with self.assertRaisesRegex(ValueError, "max_window"):
            build_snapshot(records, learned=False, config=BuilderConfig(max_window=2))

    def test_serialization_integrity_and_certificate_validation(self):
        snapshot = build_snapshot(Records((0, 1, 1, 7), (3, 2, 1, 0), 3, 2), fanout=3, leaf_capacity=1)
        restored = Snapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))
        self.assertEqual(restored, snapshot)
        self.assertEqual(restored.snapshot_hash, snapshot.snapshot_hash)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            snapshot.save(path)
            self.assertEqual(Snapshot.load(path), snapshot)
        tampered = copy.deepcopy(snapshot.to_dict())
        tampered["root"]["model"]["e_high"] += 1
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            Snapshot.from_dict(tampered)
        payload = {key: value for key, value in tampered.items() if key != "snapshot_hash"}
        tampered["snapshot_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "validation failed"):
            Snapshot.from_dict(tampered)

    def test_validation_empty_and_capacity(self):
        empty = build_snapshot(Records((), key_width=64, payload_width=0))
        self.assertTrue(empty.root.is_leaf)
        self.assertEqual(empty.records.q, 1)
        self.assertEqual(empty.path_bits, 0)
        self.assertEqual(empty.rank(1 << 64), 0)
        self.assertEqual(Records((0,)).payload_width, 0)
        for count in (1, 2, 3, 4, 7, 8, 9, 16, 17):
            self.assertEqual(Records((0,) * count).q, count.bit_length())
        invalid_records = [dict(keys=(1, 0)), dict(keys=(-1,)), dict(keys=(4,), key_width=2), dict(keys=(0,), payloads=(1,), payload_width=0), dict(keys=(0, 1), payloads=(1,)), dict(keys=(True,)), dict(keys=(1.5,)), dict(keys=(), key_width=0)]
        for parameters in invalid_records:
            with self.assertRaises(ValueError):
                Records(**parameters)
        invalid_configs = [dict(fanouts=(1,)), dict(precisions=(-1,)), dict(tile_sizes=(0,)), dict(epsilon=0), dict(epsilon=1), dict(epsilon=float("nan")), dict(max_qubits=0), dict(max_depth=-1), dict(max_window=0)]
        for parameters in invalid_configs:
            with self.assertRaises(ValueError):
                BuilderConfig(**parameters)
        with self.assertRaisesRegex(ValueError, "max_depth"):
            build_snapshot(Records((0, 1), key_width=1), config=BuilderConfig(leaf_capacity=1, max_depth=0))
        for threshold in (-1, 1 << 65):
            with self.assertRaises(ValueError):
                empty.rank(threshold)


if __name__ == "__main__":
    unittest.main()
