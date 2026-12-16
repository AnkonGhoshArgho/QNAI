import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from qiskit.quantum_info import Statevector


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from qnli_v3.circuits import build_range
from qnli_v3.model import Records, build_snapshot
from qnli_v3.primitives import Emitter, add_register
from qnli_v3.resources import native_compile
from qnli_v3.validation import ideal_range, pack, sparse_evolve, state_error


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_hashes():
    modules = ("__init__", "circuits", "model", "primitives", "resources", "qsvt",
               "compact_qsvt", "shared", "memory", "traversal", "validation", "calibrated")
    paths = [PROJECT / "qnli_v3" / f"{module}.py" for module in modules]
    paths.extend(sorted((PROJECT / "qnli_v3" / "phase_plans").glob("*.json")))
    paths.append(Path(__file__).resolve())
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def integrated_witnesses(output, epsilon, hashes):
    records = Records([0, 1, 2], [1, 0, 1], 2, 1)
    builder = dict(fanout=3, leaf_capacity=1, precision=2)
    snapshot = build_snapshot(records, **builder)
    query = build_range(snapshot, epsilon=epsilon, preparation="compact")
    reference = query.emitter.alloc_fresh(1)[0]
    branches = [(0, 3), (3, 1), (1, 1)]
    initial, expected = {}, {}
    for index, (lower, upper) in enumerate(branches):
        amplitude = cmath.exp(.23j * index) / math.sqrt(len(branches))
        external = (index & 1) << reference
        source = pack(query.registers["lower"], lower) | pack(query.registers["upper"], upper) | external
        initial[source] = amplitude
        for address, value in ideal_range(query, snapshot, lower, upper).items():
            expected[address | external] = amplitude * value
    started = time.perf_counter()
    actual = sparse_evolve(query.circuit, initial, timeout=180)
    observed_error = state_error(actual, expected)
    if observed_error > epsilon:
        raise RuntimeError(f"Integrated coherent logical witness failed: {observed_error}")
    common = dict(status="PASS", requested_error=epsilon, source_sha256=hashes,
                  source_hash_scope="Construction, arithmetic, memory, traversal, preparation, validation and native compilation mechanisms; all packaged phase plans; this generator. CLI and planner workflows are excluded.",
                  generator_command=f"python scripts/generate_compact_witnesses.py --epsilon {epsilon}",
                  dataset=records.to_dict(), builder=builder, snapshot_hash=snapshot.snapshot_hash,
                  physical_qubits=query.circuit.num_qubits, includes_external_reference_qubit=True)
    logical = dict(common,
                   scope="Actual emitted logical Qiskit circuit, complex superposition of a nonempty range, a reversed empty range and a singleton range. All private wires, external-reference correlations and query-relative phases are included. Default-accuracy native evolution is certified separately.",
                   observed_error_plus_discard_bound=observed_error,
                   discarded_norm_bound=actual.discarded_norm_bound,
                   final_sparse_states=len(actual), logical_gates=len(query.circuit.data),
                   seconds=time.perf_counter() - started,
                   coherent_query_branches=branches,
                   branch_amplitude="exp(0.23j * branch_index) / sqrt(3)",
                   external_reference="Fresh physical qubit equals branch index modulo two.",
                   preparation=query.metadata["preparation"])
    write_json(output / "coherent_default_witness.json", logical)
    print(f"Logical integrated witness: error {observed_error:.8g}, {len(query.circuit.data)} gates, {query.circuit.num_qubits} qubits", flush=True)
    allowance = query.metadata["preparation"]["native_synthesis_error_allowance"]
    native, metrics = native_compile(query.circuit, epsilon=allowance)
    catalog = metrics.pop("rotation_catalog")
    catalog_bytes = canonical(catalog)
    catalog_path = output / "coherent_default_native_rotations.json"
    catalog_path.write_bytes(catalog_bytes + b"\n")
    logical_bound = query.metadata["preparation"]["logical_state_error_bound"]
    native_bound = metrics["synthesis_operator_error_bound"]
    total_bound = math.nextafter(math.fsum([logical_bound, native_bound]), math.inf)
    if total_bound > epsilon:
        raise RuntimeError(f"Integrated end-to-end certificate failed: {total_bound}")
    original_operations = dict(native.count_ops())
    del native
    replay_query = build_range(snapshot, epsilon=epsilon, preparation="compact",
                               qsvt_plan=query.metadata["preparation"]["phase_plan"])
    replay_query.emitter.alloc_fresh(1)
    replay_native, replay_metrics = native_compile(replay_query.circuit, epsilon=allowance,
                                                   rotation_catalog=catalog)
    replay_pass = (dict(replay_native.count_ops()) == original_operations
                   and replay_metrics["synthesis_operator_error_bound"] == native_bound)
    if not replay_pass:
        raise RuntimeError("Frozen phase-plan and native-catalog replay differs")
    certificate = dict(common,
                       scope="Complete integrated range circuit: two shared learned-hierarchy rank traversals, count arithmetic, compact phase-correct preparation, guarded record loading and exact cleanup. Native Clifford+T gates are actually emitted. No full-state default-accuracy native simulation is claimed.",
                       requested_end_to_end_state_error=epsilon,
                       logical_uniform_state_error_bound=logical_bound,
                       native_full_operator_error_bound=native_bound,
                       end_to_end_uniform_state_error_bound=total_bound,
                       native_rotation_catalog_file=catalog_path.name,
                       native_rotation_catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
                       native_rotation_catalog_canonical_sha256=hashlib.sha256(catalog_bytes).hexdigest(),
                       metrics=metrics, preparation=query.metadata["preparation"],
                       frozen_catalog_replay=dict(status="PASS", native_operations_identical=True,
                                                  interval_error_certificate_identical=True,
                                                  source="FROZEN_PHASE_PLAN_AND_INTERVAL_REVALIDATED_ROTATION_CATALOG"))
    write_json(output / "coherent_default_native_certificate.json", certificate)
    print(f"Native integrated certificate: {metrics['native_gates']} gates, total bound {total_bound:.8g}", flush=True)


def adder_witness(output, hashes):
    emitter = Emitter()
    source, target, controls = emitter.alloc(3), emitter.alloc(3), emitter.alloc(2)
    emitter.alloc(1)
    add_register(emitter, source, target, controls)
    native, metrics = native_compile(emitter.qc)
    rng = np.random.default_rng(173)
    amplitudes = rng.normal(size=512) + 1j * rng.normal(size=512)
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(1 << emitter.qc.num_qubits, dtype=complex)
    expected = np.zeros_like(initial)
    for address, amplitude in enumerate(amplitudes):
        initial[address] = amplitude
        x, y, guard = address & 7, (address >> 3) & 7, (address >> 6) & 3
        destination = (address & ~(7 << 3)) | (((y + (x if guard == 3 else 0)) & 7) << 3)
        expected[destination] = amplitude
    actual = Statevector(initial).evolve(native).data
    error = float(np.linalg.norm(actual - expected))
    if error > 1e-11:
        raise RuntimeError(f"Controlled coherent Cuccaro adder witness failed: {error}")
    write_json(output / "cuccaro_coherent_native_witness.json", dict(
        status="PASS", scope="Actual native controlled modulo-8 Cuccaro MAJ/UMA adder. Complex amplitudes cover every source, target, two-control and external-reference basis state; all private carry helpers must return to zero.",
        primary_source="https://arxiv.org/abs/quant-ph/0410184",
        full_state_error=error, coherent_nonzero_input_amplitudes=512,
        numpy_random_seed=173, physical_qubits=emitter.qc.num_qubits,
        logical_gates=len(emitter.qc.data), native_gates=metrics["native_gates"],
        native_operations=dict(native.count_ops()), source_sha256=hashes,
        generator_command="python scripts/generate_compact_witnesses.py"))
    print(f"Native coherent Cuccaro witness: error {error:.8g}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PROJECT / "reviews")
    parser.add_argument("--epsilon", type=float, default=1e-10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    integrated_witnesses(args.output, args.epsilon, hashes)
    adder_witness(args.output, hashes)
    if source_hashes() != hashes:
        raise RuntimeError("Mechanism sources changed while witnesses were generated; rerun the generator")


if __name__ == "__main__":
    main()
