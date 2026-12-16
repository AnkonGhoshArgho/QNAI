import argparse
import bisect
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qnli_v3.benchmark import source_hashes
from qnli_v3.model import Records, Snapshot, build_snapshot, predictor_diagnostics
from qnli_v3.planner import _write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/precision_fix/audit.json")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Precision audit output must be a new file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes(ROOT)
    hashes[str(Path(__file__).resolve().relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {"status": "PENDING", "scope": "unchanged released real-data samples; fitting, certificates and exact ranks; no new resource advantage claim",
              "source_sha256": hashes, "cases": []}
    for path in sorted((ROOT / "results/real_release").glob("*/records.json")):
        records = Records.from_dict(json.loads(path.read_text()))
        fixed = build_snapshot(records, fanout=2, leaf_capacity=4, precision=0, precision_policy="fixed")
        corrected = build_snapshot(records, fanout=2, leaf_capacity=4, precision=0)
        if fixed.records != corrected.records or fixed.records != records:
            raise ValueError("Precision repair changed the data")
        if [(n.start, n.end) for n in fixed.nodes] != [(n.start, n.end) for n in corrected.nodes]:
            raise ValueError("Precision repair changed the comparison topology")
        diagnostics = predictor_diagnostics(corrected)
        if diagnostics["slope_underflows"] or any(Fraction(row["linear_quantization_error_bound"]) > Fraction(1, 4) for row in diagnostics["nodes"]):
            raise ValueError("Automatic precision failed its coefficient guarantee")
        queries = {0, 1 << records.key_width, (1 << (records.key_width + 1)) - 1}
        for key in records.keys:
            queries.update((max(0, key - 1), key, min(1 << records.key_width, key + 1)))
        queries.update((left + right) // 2 for left, right in zip(records.keys, records.keys[1:]))
        for threshold in queries:
            expected = bisect.bisect_left(records.keys, threshold) if threshold <= 1 << records.key_width else 0
            if corrected.rank(threshold) != expected:
                raise ValueError("Corrected rank differs from the independent sorted-array answer")
        if Snapshot.from_dict(corrected.to_dict()) != corrected:
            raise ValueError("Corrected frozen snapshot did not round-trip")
        folder = args.output.parent / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        corrected.save(folder / "snapshot.json")
        report["cases"].append({"case": path.parent.name, "records_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "records_fingerprint": records.fingerprint, "raw_keys_changed": False, "independent_rank_checks": len(queries),
            "before": predictor_diagnostics(fixed), "after": diagnostics})
    if not report["cases"]:
        raise ValueError("No released real-data samples found")
    report["status"] = "PASS"
    report["before_underflows"] = sum(case["before"]["slope_underflows"] for case in report["cases"])
    report["after_underflows"] = sum(case["after"]["slope_underflows"] for case in report["cases"])
    report["positive_fitted_slopes_retained"] = sum(case["after"]["nonzero_quantized_slopes"] for case in report["cases"])
    report["variable_prediction_nodes"] = sum(row["prediction_span"] > 0 for case in report["cases"] for row in case["after"]["nodes"])
    _write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("status", "before_underflows", "after_underflows", "positive_fitted_slopes_retained", "variable_prediction_nodes")}, indent=2))


if __name__ == "__main__":
    main()
