import pytest

from qnai.provable_study import _save_checked
from scripts.analyze_provable_study import compact_rows, export, restore_rows


def test_compact_evidence_preserves_shared_identities_and_nested_candidate_data():
    identity = "12" * 32
    rows = [{"candidate": identity, "parent": identity, "values": [0, None, True,
             {"bounds": [12, 12], "node": "ab" * 32}], "scope": "post_selection"}]
    identifiers = {}
    encoded = compact_rows(rows, identifiers)
    assert encoded[0]["candidate"] == encoded[0]["parent"]
    assert len(identifiers) == 2
    assert restore_rows(encoded, list(identifiers)) == rows
    assert rows[0]["candidate"] == identity


def test_reserved_reference_cannot_silently_change_original_evidence():
    with pytest.raises(ValueError, match="Reserved"):
        compact_rows([{"nested": {"$id": 0}}], {})


def test_running_study_cannot_be_published_as_a_completed_comparison(tmp_path):
    study, output = tmp_path / "study", tmp_path / "export"
    study.mkdir()
    _save_checked(study / "manifest.json", {"identity": {}})
    _save_checked(study / "runtime.json", {"status": "RUNNING"})
    with pytest.raises(ValueError, match="terminal completed"):
        export(study, output)
    assert not output.exists()


def test_export_cannot_replace_evidence_from_another_frozen_study(tmp_path):
    study, output = tmp_path / "study", tmp_path / "export"
    study.mkdir()
    output.mkdir()
    _save_checked(study / "manifest.json", {"identity": {"setting": "current"}})
    _save_checked(study / "runtime.json", {"status": "COMPLETE"})
    _save_checked(output / "provenance.json", {"study_manifest": {"identity": {"setting": "other"}}})
    with pytest.raises(ValueError, match="different frozen study"):
        export(study, output)
