import json
from importlib.resources import files

import pytest

import qnai
from qnai.cli import main


def test_public_api_preserves_the_audited_engine_contract():
    from qnli_v3.model import Records
    assert qnai.Records is Records
    records = qnai.Records([1, 3, 3], [0, 1, 2], 2, 2)
    snapshot = qnai.build_snapshot(records, leaf_capacity=2)
    assert [snapshot.rank(value) for value in range(5)] == [0, 0, 1, 1, 3]


def test_installed_distribution_includes_the_certified_default_phase_plan():
    plans = [json.loads(path.read_text()) for path in files("qnli_v3").joinpath("phase_plans").iterdir()
             if path.name.endswith(".json")]
    matches = [plan for plan in plans if plan["epsilon_hex"] == float(1e-10).hex()]
    assert len(matches) == 1 and matches[0]["degree"] == 141


@pytest.mark.parametrize("arguments", [["--help"], ["build", "--help"]])
def test_public_command_help_uses_the_project_name(arguments, capsys):
    with pytest.raises(SystemExit) as exited:
        main(arguments)
    assert exited.value.code == 0
    output = capsys.readouterr().out
    assert "usage: qnai" in output
    assert "qnli-v3" not in output


def test_public_build_and_frozen_replay_work_in_the_standalone_project(tmp_path, capsys):
    source = tmp_path / "records.json"
    source.write_text(json.dumps(qnai.Records([0, 1, 1], key_width=1).to_dict()))
    run = tmp_path / "run"
    assert main(["build", "--input", str(source), "--output", str(run), "--range-calls", "0",
                 "--builder", "balanced", "--precisions", "0", "--no-auto-tiles",
                 "--corrections", "binary", "--refinement-steps", "0", "--candidate-limit", "2"]) == 0
    assert main(["replay", "--run", str(run), "--operation", "point"]) == 0
    assert "IDENTICAL_RESOURCES" in capsys.readouterr().out
