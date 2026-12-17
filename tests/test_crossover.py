import json
from pathlib import Path
import time

import numpy as np
import pytest

from qnai.counting import counting_backend, count_resources
from qnai import crossover
from qnai.crossover import nested_ordinals, thresholds, ratio_rows, summarize, validate_classical, make_workload, completed_operations, explain_costs
from qnli_v3.circuits import build_point
from qnli_v3.model import Records, build_snapshot
from qnli_v3.primitives import Emitter
from qnli_v3 import primitives
from qnli_v3.resources import native_compile


def _sequence(circuit):
    return [(item.operation.name, tuple(circuit.find_bit(bit).index for bit in item.qubits))
            for item in circuit.data]


def _symbolic_sequence(circuit):
    return [(name, bits) for block in circuit.data for name, bits, angle in block.gates()]


@pytest.mark.parametrize("width,controls,value", [(1, 0, 1), (4, 0, -3), (5, 2, 19), (6, 3, 63), (0, 0, 0)])
def test_symbolic_addition_and_adjoint_match_every_emitted_gate(width, controls, value):
    def build():
        e = Emitter()
        bits, selectors = e.alloc(width), e.alloc(controls)
        begin = e.mark()
        primitives.add_const(e, bits, value, selectors)
        e.uncompute(begin)
        return e
    actual = build()
    with counting_backend():
        counted = build()
    assert actual.qc.num_qubits == counted.qc.num_qubits
    assert _sequence(actual.qc) == _symbolic_sequence(counted.qc)
    assert dict(actual.qc.count_ops()) == dict(counted.qc.count_ops())


@pytest.mark.parametrize("widths", [(1, 3, 1), (2, 3, 5), (4, 2, 3)])
def test_symbolic_multiplication_and_inverse_match_actual_emission(widths):
    def build():
        e = Emitter()
        source, coefficient, target = [e.alloc(width) for width in widths]
        begin = e.mark()
        primitives.multiply_accumulate(e, source, coefficient, target)
        e.uncompute(begin)
        return e
    actual = build()
    with counting_backend():
        counted = build()
    assert actual.qc.num_qubits == counted.qc.num_qubits
    assert _sequence(actual.qc) == _symbolic_sequence(counted.qc)


@pytest.mark.parametrize("width,rows", [(0, {0: 7}), (4, {0: 3, 2: 0, 6: 13, 15: 1}), (3, {}), (2, {0: 1, 1: 3, 2: 5, 3: 7})])
def test_symbolic_qrom_including_inverse_matches_gate_order(width, rows):
    def build():
        e = Emitter()
        address, target = e.alloc(width), e.alloc(4)
        begin = e.mark()
        primitives.sparse_qrom(e, address, target, rows)
        e.uncompute(begin)
        return e
    actual = build()
    with counting_backend():
        counted = build()
    assert _sequence(actual.qc) == _symbolic_sequence(counted.qc)
    assert dict(actual.qc.count_ops()) == dict(counted.qc.count_ops())
    assert actual.qc.num_qubits == counted.qc.num_qubits


@pytest.mark.parametrize("learned,keys", [(False, []), (True, [0, 0, 3]), (True, [0, 2, 7, 7, 12]), (False, [0, 2, 7, 7, 12])])
def test_symbolic_query_metrics_match_actual_native_compiler(learned, keys):
    snapshot = build_snapshot(Records(keys, range(len(keys)), 4, 3), fanout=3, leaf_capacity=2,
                              precision=0, learned=learned)
    actual = build_point(snapshot)
    _, metrics = native_compile(actual.circuit, max_gates=None, max_logical_gates=None)
    with counting_backend():
        counted = build_point(snapshot)
    result = count_resources(counted, depth_work_limit=None)
    for key in ("native_gates", "logical_gates", "peak_qubits", "t_count", "t_depth", "circuit_depth", "native_operations", "logical_operations"):
        assert metrics[key] == result[key], key
    assert _sequence(actual.circuit) == _symbolic_sequence(counted.circuit)
    assert sum(result["component_native_gates"].values()) == result["native_gates"]
    assert result["ancillary_qubits"] == len(actual.private)


def test_depth_limit_preserves_complete_exact_gate_and_qubit_counts():
    snapshot = build_snapshot(Records([0, 2, 3], [0, 1, 2], 2, 2))
    with counting_backend():
        counted = build_point(snapshot)
    full = count_resources(counted, depth_work_limit=None)
    limited = count_resources(counted, depth_work_limit=1)
    assert limited["native_gates"] == full["native_gates"]
    assert limited["t_count"] == full["t_count"]
    assert limited["peak_qubits"] == full["peak_qubits"]
    assert limited["t_depth"] is None
    assert limited["circuit_depth"] is None
    assert limited["circuit_depth_lower_bound"] <= full["circuit_depth"] <= limited["circuit_depth_upper_bound"]


def test_counting_context_restores_engine_after_failure():
    original = primitives.add_const
    with pytest.raises(RuntimeError):
        with counting_backend():
            assert primitives.add_const is not original
            raise RuntimeError("injected failure")
    assert primitives.add_const is original
    assert type(Emitter().qc).__name__ == "_CappedCircuit"


def test_nested_uniform_subsets_are_deterministic_and_prefix_stable():
    small, large = nested_ordinals(1000, 100, 42), nested_ordinals(1000, 200, 42)
    assert np.array_equal(small, large[:100])
    assert len(set(map(int, large))) == len(large)
    assert np.all(large < 1000)
    assert not np.array_equal(large, nested_ordinals(1000, 200, 43))
    with pytest.raises(ValueError):
        nested_ordinals(10, 11, 42)


def test_explicit_size_plan_preserves_exact_record_counts_and_default_doublings():
    sizes = [1500000, 2000000, 2500000, 3000000, 3500000, 4000000]
    assert crossover.planned_sizes(dict(sizes=sizes, initial_size=1024, max_size=1048576)) == sizes
    assert crossover.planned_sizes(dict(initial_size=1024, max_size=5000)) == [1024, 2048, 4096]
    with pytest.raises(ValueError, match="strictly increasing"):
        crossover.planned_sizes(dict(sizes=[]))


@pytest.mark.parametrize("sizes", [[0], [-1, 2], [2, 2], [4, 3]])
def test_invalid_explicit_sizes_fail_before_creating_a_run(tmp_path, capsys, sizes):
    output = tmp_path / "study"
    with pytest.raises(SystemExit) as error:
        crossover.main(["--sizes", *map(str, sizes), "--output", str(output)])
    assert error.value.code == 2
    assert "strictly increasing" in capsys.readouterr().err
    assert not output.exists()


def test_explicit_schedule_thresholds_use_consecutive_planned_sizes():
    sizes = [1500000, 2000000, 2500000, 3000000]
    rows = [dict(n=n, ratio=r) for n, r in zip(sizes, [1.1, .97, .93, .91])]
    result = thresholds(rows, schedule=sizes)
    assert result["size_progression"] == "explicit_schedule"
    assert result["growth_factor"] is None
    assert result["positive_trend"]["confirmed_at"] == 2500000
    assert result["crossover"]["observed_at"] == 2000000
    assert result["crossover"]["confirmed_at"] == 2500000
    assert result["crossover"]["bracket"] == [1500000, 2000000]
    assert not result["crossover"]["left_censored"]
    assert not result["crossover"]["missing_predecessor"]
    assert thresholds([dict(n=sizes[0], ratio=.9), dict(n=sizes[2], ratio=.8)], schedule=sizes)["crossover"] is None
    missing = thresholds(rows[1:], schedule=sizes)["crossover"]
    assert missing["missing_predecessor"]
    assert not missing["left_censored"]
    assert thresholds(rows[1:], schedule=sizes[1:])["crossover"]["left_censored"]
    rows[1]["ratio"] = None
    assert thresholds(rows, schedule=sizes)["positive_trend"] is None
    with pytest.raises(ValueError, match="planned size"):
        thresholds([dict(n=1234, ratio=.9)], schedule=sizes)


def test_threshold_definitions_and_finite_crossover_bracket():
    rows = [dict(n=n, ratio=r) for n, r in ((4096, 1.10), (8192, 1.07), (16384, 1.03), (32768, .97), (65536, .92))]
    result = thresholds(rows)
    assert result["positive_trend"]["beginning"] == 4096
    assert result["positive_trend"]["confirmed_at"] == 16384
    assert result["crossover"]["observed_at"] == 32768
    assert result["crossover"]["confirmed_at"] == 65536
    assert result["crossover"]["bracket"] == [16384, 32768]


def test_thresholds_do_not_bridge_missing_sizes_or_use_negligible_changes():
    assert thresholds([dict(n=1, ratio=.9), dict(n=4, ratio=.8)])["crossover"] is None
    assert thresholds([dict(n=1, ratio=1.1), dict(n=2, ratio=1.099), dict(n=4, ratio=1.098)])["positive_trend"] is None
    missing = [dict(n=1, ratio=1.1), dict(n=2, ratio=None), dict(n=4, ratio=.8)]
    assert thresholds(missing)["positive_trend"] is None
    assert thresholds(missing)["crossover"] is None
    assert thresholds([dict(n=1, ratio=.9), dict(n=2, ratio=1.01)])["crossover"] is None


def test_classical_validation_covers_duplicates_boundaries_and_fixed_topology():
    records = Records([0, 0, 7, 15, 15], [0, 1, 2, 3, 4], 4, 3)
    workload = make_workload(records, 16, 43)
    for learned in (False, True):
        snapshot = build_snapshot(records, fanout=3, leaf_capacity=2, precision=0, learned=learned)
        report = validate_classical(snapshot, workload)
        assert report["status"] == "PASS"
        assert report["slope_diagnostics"]["slope_underflows"] == 0


def _row(architecture, n=1024):
    return dict(dataset="books", replicate=0, fanout=16, n=n, operation="point", architecture=architecture,
                status="COUNTED_VALIDATED", records_fingerprint="records", topology_fingerprint="tree",
                workload_fingerprint="work", memory_backend={"lookup": "direct"}, payload_width=32,
                key_width=32, application_epsilon=1e-10, tree_height=2, one_time_classical_build_seconds=1.0,
                metrics=dict(native_gates=90 if architecture == "learned" else 100,
                             peak_qubits=12 if architecture == "learned" else 10,
                             component_native_gates={"qrom": 40, "other": 50 if architecture == "learned" else 60}, adjoint_replay_native_gates=20))


def test_ratio_matching_refuses_different_partitions_and_marks_qubit_tradeoff():
    a, b = _row("learned"), _row("separator")
    result = ratio_rows([a, b])[0]
    assert result["native_gates"] == .9
    assert result["gate_saving_with_more_qubits"]
    assert result["t_depth"] is None
    b["topology_fingerprint"] = "different"
    with pytest.raises(ValueError, match="unmatched"):
        ratio_rows([a, b])


def test_summaries_collect_saved_rows_and_keep_unrun_configurations(tmp_path):
    manifest = dict(settings=dict(initial_size=1024, max_size=2048, datasets=["books"], fanouts=[16]))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for arch in ("learned", "separator"):
        folder = tmp_path / "cases/books/subset_0/fanout_16/1024" / arch
        folder.mkdir(parents=True)
        (folder / "point.json").write_text(json.dumps(_row(arch)))
    ratios, findings = summarize(tmp_path)
    assert len(ratios) == 1
    assert ratios[0]["native_gates"] == .9
    coverage = json.loads((tmp_path / "configuration_status.json").read_text())
    assert len(coverage) == 8
    assert sum(row["status"] == "NOT_RUN" for row in coverage) == 6
    assert "<svg" in (tmp_path / "ratio_native_gates.svg").read_text()


def test_resume_keeps_gate_counts_and_can_retry_an_interrupted_depth(tmp_path):
    row = _row("learned")
    row["metrics"]["depth_status"] = "PENDING_EXACT_SCHEDULE"
    (tmp_path / "point.json").write_text(json.dumps(row))
    assert completed_operations(tmp_path) == ["point"]
    assert completed_operations(tmp_path, retry=True) == []
    row["metrics"]["depth_status"] = "NOT_COMPUTED_DEPTH_WORK_LIMIT"
    (tmp_path / "point.json").write_text(json.dumps(row))
    assert completed_operations(tmp_path, retry=True) == ["point"]


def test_thresholds_distinguish_missing_predecessor_from_left_censoring():
    result = thresholds([dict(n=1, ratio=1.1), dict(n=4, ratio=.9), dict(n=8, ratio=.8)])
    assert result["crossover"]["observed_at"] == 4
    assert result["crossover"]["missing_predecessor"]
    assert not result["crossover"]["left_censored"]


def test_component_explanation_exactly_decomposes_ratio_and_change():
    rows = [_row(arch, n) for n in (1024, 2048) for arch in ("learned", "separator")]
    rows[2]["metrics"]["native_gates"] = 80
    rows[2]["metrics"]["component_native_gates"]["other"] = 40
    report = explain_costs(rows)
    assert len(report) == 2
    assert sum(report[0]["normalized_overhead_components"].values()) == pytest.approx(-.1)
    assert sum(report[1]["normalized_component_changes"].values()) == pytest.approx(-.1)
    assert report[1]["ratio_change"] == pytest.approx(-.1)
    rows[2]["metrics"]["native_gates"] = 70
    with pytest.raises(ValueError, match="partition"):
        explain_costs(rows)


def test_explicit_schedule_component_changes_do_not_claim_doublings_or_bridge_gaps():
    sizes = [1500000, 2000000, 2500000]
    rows = [_row(arch, n) for n in sizes for arch in ("learned", "separator")]
    rows[2]["metrics"]["native_gates"] = 80
    rows[2]["metrics"]["component_native_gates"]["other"] = 40
    report = explain_costs(rows, schedule=sizes)
    assert report[1]["previous_size"] == 1500000
    assert report[1]["previous_doubling"] is None
    assert report[1]["ratio_change"] == pytest.approx(-.1)
    assert sum(report[1]["normalized_component_changes"].values()) == pytest.approx(-.1)
    gap = explain_costs(rows[:2] + rows[4:], schedule=sizes)
    assert gap[1]["previous_size"] is None
    assert gap[1]["ratio_change"] is None


def test_explicit_schedule_summary_uses_only_requested_sizes(tmp_path):
    sizes = [1500000, 2000000, 2500000]
    manifest = dict(settings=dict(sizes=sizes, initial_size=sizes[0], max_size=sizes[-1], datasets=["books"], fanouts=[16]))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for n in sizes[:2]:
        for arch in ("learned", "separator"):
            folder = tmp_path / "cases/books/subset_0/fanout_16" / str(n) / arch
            folder.mkdir(parents=True)
            (folder / "point.json").write_text(json.dumps(_row(arch, n)))
    ratios, findings = summarize(tmp_path)
    assert len(ratios) == 2
    coverage = json.loads((tmp_path / "configuration_status.json").read_text())
    assert {r["n"] for r in coverage} == set(sizes)
    assert len(coverage) == 12
    gate = next(r for r in findings if r["metric"] == "native_gates")
    assert gate["crossover"]["confirmed_at"] == sizes[1]
    assert "not dataset doublings" in (tmp_path / "conclusions.txt").read_text()
    assert "From N=1500000 to 2000000" in (tmp_path / "conclusions.txt").read_text()


def test_explicit_scan_runs_all_sizes_after_crossover_and_reuses_completed_rows(tmp_path, monkeypatch):
    source = tmp_path / "books"
    source.write_bytes(b"control-flow fixture")
    output = tmp_path / "study"
    findings = [dict(dataset="books", replicate=0, fanout=16, operation=operation, metric="native_gates",
                     crossover=dict(observed_at=3, confirmed_at=5)) for operation in ("point", "range")]
    jobs = []
    monkeypatch.setattr(crossover, "source_hashes", lambda: {})
    monkeypatch.setattr(crossover, "verify_source", lambda *args: dict(source_records=128, native_key_width=32))
    monkeypatch.setattr(crossover, "summarize", lambda *args: ([], findings))

    def run(job, *args, **kwargs):
        jobs.append(job)
        folder = Path(job["output"])
        folder.mkdir(parents=True, exist_ok=True)
        if job.get("preflight"):
            (folder / "validation.json").write_text(json.dumps(dict(status="PASS")))
        else:
            for operation in ("point", "range"):
                (folder / f"{operation}.json").write_text(json.dumps(dict(status="COUNTED_VALIDATED", metrics=dict(depth_status="NOT_COMPUTED_DEPTH_WORK_LIMIT"))))
        return dict(status="COMPLETE", elapsed_seconds=0, output=str(folder.relative_to(output)))

    monkeypatch.setattr(crossover, "_run_worker", run)
    common = ["--datasets", "books", "--books", str(source), "--sizes", "3", "5", "8", "--fanouts", "16"]
    assert crossover.main([*common, "--output", str(output)]) == 0
    assert [(j["n"], j["architecture"]) for j in jobs if not j.get("preflight")] == [(n, a) for n in (3, 5, 8) for a in ("separator", "learned")]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["settings"]["sizes"] == [3, 5, 8]
    assert manifest["settings"]["initial_size"] == 3
    assert manifest["settings"]["max_size"] == 8
    assert manifest["growth_factor"] is None
    before = {p: p.read_bytes() for p in (output / "cases").glob("*/*/*/*/*/*.json")}
    job_count = len(jobs)
    assert crossover.main([*common, "--resume", str(output), "--retry-incomplete", "--time-budget", "3600"]) == 0
    assert len(jobs) == job_count
    assert all(p.read_bytes() == content for p, content in before.items())
    assert json.loads((output / "runtime.json").read_text())["status"] == "SCAN_COMPLETE"
    with pytest.raises(SystemExit):
        crossover.main([*common[:4], "--sizes", "3", "6", "8", "--fanouts", "16", "--resume", str(output)])


def test_worker_retry_discards_a_previous_process_memory_sample(tmp_path, monkeypatch):
    folder = tmp_path / "worker"
    folder.mkdir()
    (folder / "heartbeat.json").write_text(json.dumps(dict(peak_rss_bytes=2 * 1024 ** 3)))

    class Process:
        returncode = 0

        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

    monkeypatch.setattr(crossover.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(crossover.time, "sleep", lambda seconds: None)
    event = crossover._run_worker(dict(output=str(folder)), time.monotonic() + 10, 1, tmp_path / "workers.log")
    assert event["status"] == "COMPLETE"


def test_interrupt_during_confirmation_stops_all_remaining_jobs(tmp_path, monkeypatch):
    source = tmp_path / "books"
    source.write_bytes(b"control-flow test fixture")
    output = tmp_path / "study"
    findings = [dict(dataset="books", replicate=0, fanout=16, operation=operation, metric="native_gates",
                     crossover=dict(observed_at=1024, confirmed_at=2048)) for operation in ("point", "range")]
    jobs = []
    monkeypatch.setattr(crossover, "source_hashes", lambda: {})
    monkeypatch.setattr(crossover, "verify_source", lambda *args: dict(source_records=10000, native_key_width=32))
    monkeypatch.setattr(crossover, "summarize", lambda *args: ([], findings))

    def run(job, *args, **kwargs):
        jobs.append(job)
        folder = Path(job["output"])
        folder.mkdir(parents=True, exist_ok=True)
        if job.get("preflight"):
            (folder / "validation.json").write_text(json.dumps(dict(status="PASS")))
        return dict(status="COMPLETE" if job.get("preflight") else "INTERRUPTED",
                    elapsed_seconds=0, output=str(folder.relative_to(output)))

    monkeypatch.setattr(crossover, "_run_worker", run)
    assert crossover.main(["--datasets", "books", "--books", str(source), "--max-size", "2048",
                           "--fanouts", "16", "--confirm-subset", "--output", str(output)]) == 0
    assert len([job for job in jobs if not job.get("preflight")]) == 1
    assert json.loads((output / "runtime.json").read_text())["status"] == "INTERRUPTED"
