# QNAI - Quantum Native Adaptive Index

The final architecture branch adds an opt-in ownership-aware backend with coherent
local-coordinate prediction and strong exact competitors. Start with the
[final architecture, validation and bounded results](docs/final_qnai_architecture/README.md).
Its default is exact-first. The earlier release and certified-refinement records
below retain their historical kernel scope and evidence.

The [certified learned-refinement research record](docs/certified_learned_refinement/README.md)
documents the v2 compiled-stage identity repair. The earlier v1 resource identity
can collide for valid irregular trees and must not be treated as a general sound
certificate. Historical pilot evidence is preserved with its original scope.

The opt-in `certified-learned` policy adds separator-first search, exact bucket
constraints and logical-qubit allocator replay. Its [fresh results and decision](docs/certified_learned_refinement/decision.md)
show learned gate savings at 4K with higher qubit use, alongside negative 1K and
strict-cap results. The normalized-coordinate backend remains disabled.

QNAI builds a static adaptive index and compiles its queries into fully coherent
Qiskit circuits. It supports exact point lookup and inclusive range queries that
prepare a uniform superposition over matching record positions, keys and payloads.

Classical fitting and layout selection happen before queries. Routing, prediction,
coherent memory selection, exact correction and cleanup execute inside the quantum
circuit. Queries use no measurements, resets, postselection or query-dependent CPU
calls. Dataset values are frozen read-only constants rather than unknown quantum
input or assumed constant-cost hardware QRAM.

Version 0.2.1 fixes positive slopes being rounded to zero on native-width keys.
Construction now uses automatic, per-node coefficient precision by default.
The [precision audit](docs/precision_policy.md) records the cause, mathematical
bound, regression checks and remaining resource limit.

The [crossover benchmark](docs/crossover_benchmark.md) compares corrected learned
routing with matched separator trees on nested real SOSD Books and Facebook
subsets. It saves exact symbolic gate counts, qubits, component costs, threshold
tables and plots without constructing the full large circuits:

```sh
.venv/bin/python -m pip install -r requirements.lock
./run_qnai.sh crossover --output runs/crossover_books_facebook
```

## Provable resource refinement

The opt-in [provable refinement policy](docs/provable_resource_refinement/README.md)
adds complete shared-stage blocker analysis and compiler-derived gate certificates
before full candidate evaluation. The existing diverse and legacy policies remain
available. Run its guarded real-data comparison with
~~~sh
./run_qnai.sh provable-study --output runs/provable_resource_pilot
~~~
The [proof](docs/architecture/provable_resource_refinement.md) states its backend
assumptions and separates gate certificates from peak-qubit feasibility.

## Install

Python 3.12 or newer is required. From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e .
```

The `qnai` Python package, `qnai` console command and `run_qnai.sh` use the same
implementation. Activate the environment to use the console command directly:

```sh
source .venv/bin/activate
qnai --help
```

## Quick start

The repository includes unchanged small samples from verified real SOSD sources.
This command needs no dataset download:

```sh
./run_qnai.sh build \
  --input results/real_release/books_200M_uint32_8/records.json \
  --fanouts 2 4 --leaf-capacities 4 --precisions 0 8 \
  --epsilon 1e-6 --candidate-limit 4 --refinement-budget 1 \
  --no-auto-tiles --corrections binary \
  --output runs/quickstart

./run_qnai.sh replay --run runs/quickstart
```

Output directories must be new or empty. The planner saves every proposed
configuration, complete metrics for completed operations, explicit rejection
reasons, the selected snapshot, phase plans and native synthesis factors.

For user input, provide JSON with `keys`, `payloads`, `key_width` and
`payload_width`. Keys must already be sorted. Duplicate order is preserved.
Empty data and zero-width payloads are supported.

The Python API exposes the same builders:

```python
from qnai import Records, build_snapshot, build_point, build_range

records = Records([1, 3, 3, 8], [0, 1, 2, 3], key_width=4, payload_width=2)
snapshot = build_snapshot(records, fanout=2, leaf_capacity=2, precision=8)
point = build_point(snapshot)
range_query = build_range(snapshot, epsilon=1e-6)
```

The constructed records above illustrate the interface. Performance evidence uses
unchanged real-data samples.

## Architecture

- Adaptive contiguous partitions support configurable fanouts, per-node fixed-point
  precision, learned nodes, exact separator nodes, local fallback, splits and merges.
- Exact rational fitting and plateau certificates cover the complete owned integer
  query domain, including gaps and duplicates. Window budgets never truncate coverage.
- Automatic precision treats requested fractional widths as lower bounds. It bounds
  linear-score quantization error by one quarter of a rank and retains every
  positive fitted slope. `--precision-policy fixed` enables explicit fixed-width
  comparisons. Actual widths and underflow diagnostics are saved per node.
- Sparse coherent catalogs select shared arithmetic. Direct access and guarded
  reusable tiles include their complete selectors and inverse operations.
- Raw, common-prefix and base-delta tiles support resident binary or count correction.
  Data-derived tile sizes are checked against actual emitted qubit limits.
- Child-path history is the primary traversal. Full-node-ID and level-ID controls
  include their address mapping and cleanup costs.
- Point lookup XORs an exact answer into an arbitrary output register. Missing keys
  contribute zero, and duplicates return their first position.
- Range queries compute two exact boundaries and use phase-correct compact QSVT.
  Empty and reversed ranges return a flag. All private-wire leakage and relative
  phases are included in the full-state error certificate.
- Unitary SelectSwap, recursive cubic QSVT and certified calibrated-prefix
  preparation are separately costed alternatives.
- Native compilation uses a frozen seven-T Toffoli and paired Ross–Selinger rotation
  factors with directed interval operator-error bounds and true-adjoint cleanup.

At accuracy `1e-10`, compact preparation uses degree 141, 141 base preparations,
141 projected phases and two retained controls. An interval Banach certificate
bounds an exact phase solution, followed by rigorous stored-angle and synthesis
error bounds. Packaged phase plans are revalidated before use.

The planner compares actual complete circuits by native gates, peak qubits,
workload depth, classical storage and a canonical identifier. Its finite recorded
search makes no global optimality claim. Classical storage includes records and
models once plus the union of materialized catalogs used by both query operations.

The architecture specification and component proofs are in
[docs/architecture](docs/architecture). They retain their original QNLI design name.
The implementation map is [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Verification and saved evidence

```sh
./run_qnai.sh verify
.venv/bin/python release.py
```

The original audited implementation passed 186 tests and eight subtests. Its default
integrated range witness has a certified total state-error bound of `4.73e-11` at
a requested tolerance of `1e-10`. The standalone project additionally tests its
public package, command help, installed phase plans and frozen replay.

The current precision-fix release passed **207 tests and eight subtests**. The four
unchanged real-data samples retain all twenty positive fitted slopes, with zero
underflows. Fourteen predictors now vary over their owned domains. Remaining
constant discrete predictions and the cost of real coefficient arithmetic are
reported separately from slope retention.

The preserved real-data smoke evaluation contains four Books/Facebook sample
cases, four primary comparison arms and frozen-layout ablations. Of 96 candidates,
92 completed both query operations and four hit the qubit cap after completing
point metrics. The separator with direct memory was selected in all four cases.
These small samples do not establish a learned-index resource advantage or
large-scale speedup.
They used the old underflowing fixed-precision seed and should not be used to judge
the quality or cost of correctly represented learned predictors.

[VALIDATION.md](VALIDATION.md) records the evidence and limitations. Results,
source hashes, reviewed certificates and rejection outcomes are preserved under
[results](results) and [reviews](reviews). The internal `qnli_v3` namespace and
historical identifiers remain available. The original source is archived in
`qnai/archives/v0.2.0/` so its hashes and earlier results can still be checked.
The public project and API are QNAI, with automatic precision enabled in new runs.

To replay a saved benchmark candidate:

```sh
.venv/bin/python scripts/replay_candidate.py \
  --source-version v0.2.0 \
  --candidate results/real_release/books_200M_uint32_8/separator_direct/candidate_0000
```

To regenerate default coherent and native certificates:

```sh
.venv/bin/python scripts/generate_compact_witnesses.py --epsilon 1e-10 --output runs/current_certificates
```

## Real-data benchmarks

Full SOSD source files are not bundled. Obtain the original files using the
[official SOSD download script](https://github.com/learnedsystems/SOSD/blob/master/scripts/download.sh)
and put the decompressed files in `data/`. QNAI verifies complete source checksums
and preserves native 32/64-bit keys and source-ordinal payloads.

```sh
./run_qnai.sh benchmark \
  --sources data/books_200M_uint32 data/fb_200M_uint64 \
  --sizes 16 32 100 --budget-per-arm 4 --epsilon 1e-6 \
  --output runs/real_comparison
```

The four arms compare separator/learned hierarchies with direct/blocked memory.
They share data, query workloads, compiler, accuracy and resource limits. Full-ID,
level-ID, SelectSwap and older preparation ablations retain the same frozen tree
and coefficients. All omitted proposals and capped outcomes are recorded.
Sampling a source and compiling its entire dataset are separate experiments.

Actual CPU interpreter timing is an optional separate operation:

```sh
./run_qnai.sh time \
  --candidate runs/quickstart/candidate_0000 \
  --query-count 8 --repetitions 3 --warmup 1 \
  --output runs/quickstart_cpu.json
```

Training, construction, compilation and verification are excluded from timed
execution. Machine, backend, workload, warmup, repetitions and limits are saved.
CPU simulator throughput is not quantum hardware throughput. Gate counts are
never converted into throughput.

## Research foundations

The coherent real-part transformation follows
[Gilyén et al.](https://arxiv.org/abs/1806.01838). Rotation synthesis follows
[Ross and Selinger](https://arxiv.org/abs/1403.2975). Correctness is supported by
component arguments, executable interval certificates, circuit tests and disclosed
cross-reviews. The numerical certificates are not proof-assistant artifacts.
Device routing, noise and fault-tolerant scheduling are separate deployment costs.
