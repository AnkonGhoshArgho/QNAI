from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from qnli_v3.model import predictor_diagnostics
from qnli_v3.planner import _write_json


ANALYTICS_FORMAT = "qnai.analytics.v1"
LEGACY_SERIALIZERS = {
    "da33f58b76da42bd9148b169ff6522db63b2992d31cf3fe857b12fab7e5c3e1e",
    "e9f983b86d312d29c4257a8c6d261dad86c8958f4efedc3d7ca86fba0562fca3",
}
LEGACY_MEMORY = "2079b944eba1c7b6e9348aca568db47a988fdf47715385d6ad051995b9a3d139"
STORAGE_UPGRADE_TARGETS = {
    "qnai/crossover.py": "703ad188f846fe1a534d347512a6b61b790715aa3d638d14ebfc2a370cd8533e",
    "qnli_v3/memory.py": "93c0eb59b4d0e15b98d340bed370ed1499b08a41deb7b9da3103323da9f56714",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def distribution(values):
    counts = Counter(values)
    return dict(count=sum(counts.values()), minimum=min(counts, default=None),
                maximum=max(counts, default=None), total=sum(value * count for value, count in counts.items()),
                histogram={str(value): count for value, count in sorted(counts.items())})


def compact_diagnostics(value):
    if "nodes" not in value:
        return dict(value)
    result = {key: item for key, item in value.items() if key != "nodes"}
    result["fractional_bits_summary"] = distribution(row["fractional_bits"] for row in value["nodes"])
    result["certified_rank_window_summary"] = distribution(row["certified_rank_window"] for row in value["nodes"])
    result["node_details_saved"] = False
    return result


def predictor_summary(snapshot, batch_size=256):
    fields = ("model_count", "positive_exact_slopes", "nonzero_quantized_slopes", "slope_underflows")
    result = dict(precision_policy=snapshot.config.precision_policy,
                  **{field: 0 for field in fields}, node_details_saved=False)
    bits, windows = Counter(), Counter()
    for start in range(0, len(snapshot.nodes), batch_size):
        view = SimpleNamespace(nodes=snapshot.nodes[start:start + batch_size], config=snapshot.config)
        report = predictor_diagnostics(view)
        for field in fields:
            result[field] += report[field]
        bits.update(row["fractional_bits"] for row in report["nodes"])
        windows.update(row["certified_rank_window"] for row in report["nodes"])
    for name, counts in (("fractional_bits_summary", bits), ("certified_rank_window_summary", windows)):
        result[name] = dict(count=sum(counts.values()), minimum=min(counts, default=None),
                            maximum=max(counts, default=None), total=sum(k * v for k, v in counts.items()),
                            histogram={str(k): v for k, v in sorted(counts.items())})
    return result


def compact_metadata(value):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in ("leaf_occupancy", "internal_occupancy", "leaf_sizes") and isinstance(item, list):
                result[key + "_summary"] = distribution(item)
            elif key == "slope_diagnostics":
                result[key] = compact_diagnostics(item)
            else:
                result[key] = compact_metadata(item)
        return result
    if isinstance(value, list):
        return [compact_metadata(item) for item in value]
    return value


def measurement_signature(row):
    fields = ("metrics", "arithmetic", "query_metadata", "correctness_status", "end_to_end_state_error_bound",
              "dataset", "n", "fanout", "architecture", "operation", "replicate", "status",
              "records_fingerprint", "topology_fingerprint", "workload_fingerprint", "snapshot_hash")
    return digest({key: row[key] for key in fields if key in row})


def storage_upgrade_allowed(previous, current):
    if previous == current:
        return True
    if previous.get("qnai/crossover.py") not in LEGACY_SERIALIZERS or previous.get("qnli_v3/memory.py") != LEGACY_MEMORY:
        return False
    if not STORAGE_UPGRADE_TARGETS or any(current.get(name) != expected for name, expected in STORAGE_UPGRADE_TARGETS.items()):
        return False
    mutable = {"qnai/crossover.py", "qnli_v3/memory.py", "qnai/artifacts.py"}
    required = {"qnai/counting.py", "qnli_v3/circuits.py", "qnli_v3/model.py", "qnli_v3/primitives.py", "qnli_v3/resources.py"}
    if not required <= previous.keys() or not required <= current.keys():
        return False
    return {k: v for k, v in previous.items() if k not in mutable} == {k: v for k, v in current.items() if k not in mutable}


def remove_sampling_cache(output):
    output = Path(output)
    removed = []
    for path in sorted(output.glob("*_ordinals_*.npy")):
        if path.is_file():
            removed.append(dict(path=str(path.relative_to(output)), bytes=path.stat().st_size))
            path.unlink()
    return removed


def compact_study(output, current_hashes=None, summarizer=None):
    output = Path(output)
    with (output / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Cannot compact a study while it is running") from error
        manifest = json.loads((output / "manifest.json").read_text())
        previous = manifest["source_hashes"]
        if current_hashes is not None and not storage_upgrade_allowed(previous, current_hashes):
            raise ValueError("Storage upgrade rejected: query/compiler sources or an unrecognized runner changed")
        revision = digest(previous)
        event = dict(created_utc=datetime.now(timezone.utc).isoformat(), format=ANALYTICS_FORMAT,
                     source_revision_id=revision, rewritten=[], removed=[], preserved_operation_rows=0)
        for path in sorted((output / "cases").glob("*/*/*/*/*/*.json")):
            if path.name not in ("point.json", "range.json", "index.json", "validation.json"):
                continue
            original_bytes = path.stat().st_size
            with path.open("rb") as stream:
                original_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            row = json.loads(path.read_text())
            signature = measurement_signature(row)
            compact = compact_metadata(row)
            compact["artifact_format"] = ANALYTICS_FORMAT
            compact.setdefault("source_revision_id", revision)
            if path.name in ("point.json", "range.json"):
                if measurement_signature(compact) != signature:
                    raise ValueError("Compaction changed a recorded measurement")
                event["preserved_operation_rows"] += 1
            _write_json(path, compact)
            event["rewritten"].append(dict(path=str(path.relative_to(output)), previous_bytes=original_bytes,
                                           bytes=path.stat().st_size, previous_sha256=original_hash,
                                           measurement_signature=signature))
        removable = [*(output / "cases").glob("*/*/*/*/*/snapshot.json"),
                     *(output / "cases").glob("*/*/*/*/*/snapshot.json.tmp"),
                     *(output / "cases").glob("*/*/*/*/*/validation.json.tmp"),
                     *(output / "cases").glob("*/*/*/*/*/index.json.tmp"), output / "results.json.tmp"]
        for path in removable:
            if path.is_file():
                event["removed"].append(dict(path=str(path.relative_to(output)), bytes=path.stat().st_size))
                path.unlink()
        event["removed"].extend(remove_sampling_cache(output))
        if current_hashes is not None and previous != current_hashes:
            source_event = dict(reason="Analytics-only storage upgrade; query builders, data model, primitives and native counter/compiler hashes are unchanged",
                                previous_source_hashes=previous, current_source_hashes=current_hashes,
                                previous_source_revision_id=revision,
                                preserved_rows=[r["path"] for r in event["rewritten"] if Path(r["path"]).name in ("point.json", "range.json")])
            manifest.setdefault("source_revisions", []).append(source_event)
            manifest["source_hashes"] = current_hashes
            preflight = output / "preflight/validation.json"
            if preflight.exists():
                preflight.replace(preflight.with_name("validation.before_storage_upgrade.json"))
        manifest["artifact_format"] = ANALYTICS_FORMAT
        _write_json(output / "manifest.json", manifest)
        audit = output / "analytics_compaction.json"
        report = json.loads(audit.read_text()) if audit.exists() else dict(events=[])
        report["events"].append(event)
        _write_json(audit, report)
        if summarizer is not None:
            summarizer(output, manifest["settings"]["minimum_improvement"])
        return event
