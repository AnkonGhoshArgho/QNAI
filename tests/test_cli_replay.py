import json

import pytest

from qnli_v3.cli import main
from qnli_v3.model import Records


def test_frozen_run_replays_actual_native_resources(tmp_path, capsys):
    source = tmp_path / "records.json"
    source.write_text(json.dumps(Records([0, 1, 1], [0, 1, 0], 1, 1).to_dict()))
    run = tmp_path / "run"
    assert main(["build", "--input", str(source), "--output", str(run), "--epsilon", "0.1",
                 "--fanouts", "3", "--leaf-capacities", "1", "--precisions", "1",
                 "--candidate-limit", "4", "--max-layouts", "2", "--refinement-budget", "1",
                 "--no-auto-tiles", "--corrections", "binary"]) == 0
    assert main(["replay", "--run", str(run)]) == 0
    assert "IDENTICAL_RESOURCES" in capsys.readouterr().out
    with pytest.raises(ValueError, match="new or empty"):
        main(["build", "--input", str(source), "--output", str(run)])
    result = json.loads((run / "provenance.json").read_text())
    assert result["source_hashes"]


def test_cli_refuses_unknown_flags_without_starting_a_run(tmp_path):
    with pytest.raises(SystemExit):
        main(["build", "--input", str(tmp_path / "missing.json"), "--output", str(tmp_path / "run"), "--typo"])


def test_cli_precision_profiles_keep_lower_precision_feasible(tmp_path):
    source = tmp_path / "records.json"
    source.write_text(json.dumps(Records([0, 1], key_width=1).to_dict()))
    run = tmp_path / "run"
    assert main(["build", "--input", str(source), "--output", str(run),
                 "--range-calls", "0", "--precisions", "0", "8", "--builder", "balanced",
                 "--no-auto-tiles", "--refinement-steps", "0", "--corrections", "binary"]) == 0
    report = json.loads((run / "plan.json").read_text())
    assert report["proposed_candidates"] == 4
    profiles = [row["spec"]["precisions"] for row in report["evaluated"] if row["spec"]["learned"]]
    assert profiles == [[0], [8], [0, 8]]
