import fcntl
import json

import pytest

from qnai import crossover
from qnai.artifacts import (ANALYTICS_FORMAT, LEGACY_MEMORY, STORAGE_UPGRADE_TARGETS, compact_diagnostics, compact_metadata,
                            compact_study, digest, distribution, measurement_signature,
                            predictor_summary, remove_sampling_cache, storage_upgrade_allowed)
from qnli_v3.memory import analyze_layout
from qnli_v3.model import Records, build_snapshot, predictor_diagnostics


def test_distributions_preserve_counts_totals_and_all_occupancies():
    assert distribution([1, 2, 2, 16]) == dict(count=4, minimum=1, maximum=16, total=21,
                                             histogram={"1": 1, "2": 2, "16": 1})
    assert distribution([]) == dict(count=0, minimum=None, maximum=None, total=0, histogram={})


@pytest.mark.parametrize("learned", [True, False])
@pytest.mark.parametrize("batch_size", [1, 3, 256])
def test_bounded_predictor_summary_matches_full_diagnostics(learned, batch_size):
    snapshot = build_snapshot(Records([0, 0, 1, 4, 8, 12, 15], range(7), 4, 3),
                              fanout=3, leaf_capacity=2, precision=0, learned=learned)
    assert predictor_summary(snapshot, batch_size) == compact_diagnostics(predictor_diagnostics(snapshot))
    report = crossover.validate_classical(snapshot, crossover.make_workload(snapshot.records, 8, 43), compact=True)
    assert report["status"] == "PASS"
    assert "nodes" not in report["slope_diagnostics"]
    assert report["slope_diagnostics"]["slope_underflows"] == 0


def test_analytics_layout_skips_snapshot_serialization_without_changing_resource_fields(monkeypatch):
    snapshot = build_snapshot(Records([0, 3, 7], [0, 1, 2], 3, 2))
    expected = analyze_layout(snapshot)

    def fail(*args):
        raise AssertionError("Analytics requested a full snapshot serialization")

    monkeypatch.setattr(type(snapshot), "to_dict", fail)
    actual = analyze_layout(snapshot, include_snapshot_size=False)
    expected["snapshot_json_bytes"] = None
    assert actual == expected


def _storage_hashes():
    result = crossover.source_hashes()
    result.update(STORAGE_UPGRADE_TARGETS)
    return result


def _legacy_hashes():
    result = _storage_hashes()
    result.pop("qnai/artifacts.py")
    result["qnai/crossover.py"] = "e9f983b86d312d29c4257a8c6d261dad86c8958f4efedc3d7ca86fba0562fca3"
    result["qnli_v3/memory.py"] = LEGACY_MEMORY
    return result


def _study(root):
    original = _legacy_hashes()
    (root / "manifest.json").write_text(json.dumps(dict(source_hashes=original,
        settings=dict(initial_size=3, max_size=5, sizes=[3, 5], datasets=["books"], fanouts=[3], minimum_improvement=.01))))
    (root / "runtime.json").write_text(json.dumps(dict(status="FAILED", elapsed_seconds=10)))
    folder = root / "cases/books/subset_0/fanout_3/3/learned"
    folder.mkdir(parents=True)
    row = dict(metrics=dict(native_gates=123, peak_qubits=9, snapshot_json_bytes=999,
                            component_native_gates=dict(qrom=100, prediction=23)),
               arithmetic=dict(status="PASS", stages=[dict(signed_numerator_width=16)]),
               query_metadata=dict(answer_format="found, rank, payload"), correctness_status="PASS",
               end_to_end_state_error_bound=0.0, dataset="books", n=3, fanout=3, architecture="learned",
               operation="point", replicate=0, status="COUNTED_VALIDATED", records_fingerprint="r",
               topology_fingerprint="t", workload_fingerprint="w", snapshot_hash="s",
               leaf_occupancy=[1, 2], internal_occupancy=[2],
               layout=dict(leaf_sizes=[1, 2], classical_storage=dict(total_bytes=123)))
    (folder / "point.json").write_text(json.dumps(row))
    (folder / "index.json").write_text(json.dumps(dict(leaf_occupancy=[1, 2])))
    (folder / "validation.json").write_text(json.dumps(dict(status="PASS", slope_diagnostics=dict(model_count=1,
        slope_underflows=0, nodes=[dict(fractional_bits=4, certified_rank_window=2)]))))
    for name in ("snapshot.json", "snapshot.json.tmp", "validation.json.tmp"):
        (folder / name).write_text("regenerable input or interrupted detail dump")
    (root / "books_ordinals_0.npy").write_bytes(b"regenerable sampling cache")
    (root / "books_source.uint32").write_bytes(b"original dataset must stay")
    (root / "results.json.tmp").write_text("interrupted duplicate summary")
    (root / "workers.log").write_text("original log")
    (root / "preflight").mkdir()
    (root / "preflight/validation.json").write_text(json.dumps(dict(status="PASS")))
    return folder, row, original


def test_compaction_preserves_every_measurement_and_audits_storage_only_upgrade(tmp_path):
    folder, before, original = _study(tmp_path)
    calls = []

    def summarize(root, minimum):
        with (root / ".study.lock").open("a") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append((root, minimum))

    current = _storage_hashes()
    report = compact_study(tmp_path, current_hashes=current, summarizer=summarize)
    after = json.loads((folder / "point.json").read_text())
    assert measurement_signature(before) == measurement_signature(after)
    assert after["metrics"] == before["metrics"]
    assert after["source_revision_id"] == digest(original)
    assert after["artifact_format"] == ANALYTICS_FORMAT
    assert after["leaf_occupancy_summary"] == distribution([1, 2])
    assert after["layout"]["leaf_sizes_summary"] == distribution([1, 2])
    assert "leaf_occupancy" not in after
    assert not (folder / "snapshot.json").exists()
    assert not (folder / "validation.json.tmp").exists()
    assert not (tmp_path / "books_ordinals_0.npy").exists()
    assert (tmp_path / "books_source.uint32").read_bytes() == b"original dataset must stay"
    assert (tmp_path / "workers.log").read_text() == "original log"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["source_hashes"] == current
    assert manifest["source_revisions"][0]["previous_source_hashes"] == original
    assert (tmp_path / "preflight/validation.before_storage_upgrade.json").exists()
    assert not (tmp_path / "preflight/validation.json").exists()
    assert report["preserved_operation_rows"] == 1
    assert calls == [(tmp_path, .01)]
    repeat = compact_study(tmp_path, current_hashes=current)
    assert repeat["preserved_operation_rows"] == 1
    assert measurement_signature(json.loads((folder / "point.json").read_text())) == measurement_signature(before)
    assert len(json.loads((tmp_path / "manifest.json").read_text())["source_revisions"]) == 1


@pytest.mark.parametrize("changed", ["qnai/counting.py", "qnli_v3/model.py", "qnli_v3/circuits.py", "qnai/crossover.py"])
def test_upgrade_rejects_scientific_changes_and_unknown_storage_versions(changed):
    before, after = _legacy_hashes(), _storage_hashes()
    assert storage_upgrade_allowed(before, after)
    after[changed] = "unrecognized-change"
    assert not storage_upgrade_allowed(before, after)


def test_adaptive_runner_is_not_a_storage_only_upgrade():
    assert not storage_upgrade_allowed(_legacy_hashes(), crossover.source_hashes())


def test_rejected_upgrade_or_running_study_cannot_remove_saved_data(tmp_path):
    folder, before, original = _study(tmp_path)
    current = crossover.source_hashes()
    current["qnai/counting.py"] = "changed"
    with pytest.raises(ValueError, match="rejected"):
        compact_study(tmp_path, current_hashes=current)
    assert (folder / "snapshot.json").exists()
    assert json.loads((folder / "point.json").read_text()) == before
    with (tmp_path / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="running"):
            compact_study(tmp_path)
    assert (folder / "snapshot.json").exists()


def test_compact_metadata_and_cache_cleanup_are_idempotent(tmp_path):
    source = dict(leaf_occupancy=[0, 1, 1], layout=dict(leaf_sizes=[0, 1, 1]), metrics=dict(native_gates=42))
    compact = compact_metadata(source)
    assert compact_metadata(compact) == compact
    (tmp_path / "books_ordinals_0.npy").write_bytes(b"cache")
    assert remove_sampling_cache(tmp_path) == [dict(path="books_ordinals_0.npy", bytes=5)]
    assert remove_sampling_cache(tmp_path) == []
