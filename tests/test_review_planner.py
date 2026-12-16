import hashlib
import json
import signal

import pytest

from qnli_v3.cli import load_books, main
from qnli_v3.model import Records
from qnli_v3.planner import CandidateSpec, bounded_time, evaluate_candidate, plan
from qnli_v3.resources import ResourceLimit


def test_review_existing_output_is_preserved(tmp_path):
    marker = tmp_path / "snapshot.json"
    marker.write_text("existing artifact\n")
    records = Records((0,), key_width=1)
    spec = CandidateSpec(learned=False)
    with pytest.raises(ValueError, match="new or empty"):
        evaluate_candidate(records, spec, tmp_path, range_calls=0)
    with pytest.raises(ValueError, match="new or empty"):
        plan(records, [spec], tmp_path, range_calls=0)
    assert marker.read_text() == "existing artifact\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["snapshot.json"]


def test_review_timeout_guard_preserves_process_alarm():
    previous_handler = signal.getsignal(signal.SIGALRM)
    with bounded_time(5):
        with pytest.raises(ValueError, match="existing process timer"):
            with bounded_time(1):
                pass
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    with pytest.raises(ResourceLimit, match="timeout"):
        with bounded_time(0.01):
            while True:
                pass
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) == previous_handler


def test_review_candidate_budget_evaluates_both_techniques(tmp_path):
    specs = [CandidateSpec(learned=False, leaf_capacity=capacity) for capacity in (1, 2)]
    specs += [CandidateSpec(learned=True, leaf_capacity=capacity) for capacity in (1, 2)]
    report = plan(Records((), key_width=1), specs, tmp_path, candidate_limit=2, range_calls=0)
    assert [row["spec"]["learned"] for row in report["evaluated"]] == [False, True]
    assert report["evaluated_by_technique"] == {"separator": 1, "learned": 1}
    assert report["omitted_by_candidate_limit"] == 2


@pytest.mark.parametrize("setting", [dict(max_qubits=1), dict(max_logical_gates=1)])
def test_review_caps_reject_during_emission(tmp_path, setting):
    result = evaluate_candidate(Records((0, 1), key_width=1), CandidateSpec(learned=False), tmp_path, range_calls=0, **setting)
    assert result["status"] == "REJECTED"
    assert "emission cap" in result["reason"]
    assert result["operations"] == {}


def test_review_repeated_range_budget_composes(tmp_path):
    result = evaluate_candidate(Records((0, 1, 1), key_width=1), CandidateSpec(learned=False), tmp_path, epsilon=0.5, point_calls=0, range_calls=3)
    assert result["status"].startswith("CERTIFIED_FEASIBLE")
    assert result["epsilon_scope"] == "TOTAL_RANGE_WORKLOAD_STATE_ERROR"
    assert result["per_range_call_epsilon"] <= 0.5 / 3
    assert result["total_range_workload_state_error_bound"] <= 0.5
    assert result["objective_native_gates"] == 3 * result["operations"]["range"]["native_gates"]


def test_review_cli_preserves_original_keys_and_source_hash(tmp_path):
    source = tmp_path / "input.json"
    records = Records((1, 1, 3), (2, 0, 1), 2, 2)
    raw = json.dumps(records.to_dict(), indent=1).encode()
    source.write_bytes(raw)
    output = tmp_path / "run"
    result = main(["build", "--input", str(source), "--range-calls", "0", "--leaf-capacities", "3", "--precisions", "0", "--candidate-limit", "2", "--output", str(output)])
    assert result == 0
    assert source.read_bytes() == raw
    provenance = json.loads((output / "provenance.json").read_text())
    saved = json.loads((output / "records.json").read_text())
    assert provenance["input"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert provenance["records_fingerprint"] == records.fingerprint
    assert saved == records.to_dict()
    previous = (output / "provenance.json").read_bytes()
    with pytest.raises(ValueError, match="new or empty"):
        main(["build", "--input", str(source), "--output", str(output)])
    assert (output / "provenance.json").read_bytes() == previous


def test_review_books_rejects_unverified_source(tmp_path):
    source = tmp_path / "books.bin"
    source.write_bytes((2).to_bytes(8, "little") + (7).to_bytes(4, "little") + (9).to_bytes(4, "little"))
    with pytest.raises(ValueError, match="official SOSD"):
        load_books(source, 1, 42)
