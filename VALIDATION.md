# Implementation and validation record

The record below describes the original fixed-precision release. The current
0.2.1 precision repair is documented in [docs/precision_policy.md](docs/precision_policy.md).
Its complete suite passed **207 tests and eight subtests**, with no failures,
errors or skips. New evidence is saved separately in results/precision_fix/ and
reviews/precision_fix/. The older performance rows used underflowing predictors
and are not an evaluation of correctly represented learned routing.

QNAI implements the revision-6 architecture using the preserved audited engine. The component map is in
IMPLEMENTATION_PLAN.md, and runnable commands are in README.md. The saved results below belong to the audited engine before the public QNAI name.

## Final checks

The final full command was:

```sh
./run_qnai.sh verify --junitxml=results/validation.xml
```

**186 tests and eight subtests passed**, with no failures, errors or skipped
checks. The JUnit record contains 194 successful entries. No Python comment tokens
were found in the package, tests or scripts.

The suite covers arbitrary and adaptive contiguous trees, mixed learned/separator
nodes, per-node precisions, empty/singleton/all-equal records, duplicate boundaries,
missing keys, sentinels, early leaves, irregular fanouts, unsigned 64-bit boundaries,
negative predictor intercepts, zero-width payloads, correction budgets, malformed
snapshots, and certificate tampering. Exact ranks and point XOR answers are checked
against independent integer references, including arbitrary initial output words.

Memory checks cover shared descriptor arithmetic, raw/prefix/delta tiles, guard
padding, resident binary/count correction, all three history encodings, coherent
SelectSwap, inverse execution and private cleanup. Nine composed range tests combine
mixed node methods with all traversal/compression choices and the three preparation
backends. They compare full complex states with an external reference. One composed
SelectSwap/ID/tile range also executes its complete native circuit. Phase alignment,
postselection and discarding private wires are not used.

Planner/workflow regressions check complete-cost refinement, cached seeds, rejected
initial seeds, finite budgets, full proposal preservation, deterministic tie rules,
four comparison arms, immutable ablations, source-bound verification caches, workload
reproducibility, actual CPU timing, skipped outcomes and frozen replay.

## Independent cross-reviews

Three contributors reviewed other contributors' work and documented their own
implementation boundaries. Their own component tests are not presented as independent
review of those components.

| Review | Record | Independent focus |
|---|---|---|
| Algorithms | reviews/algorithm_review.md | Exact circuit integration, planner budgets, cached costs, candidate construction, frozen ablations and data ingestion |
| Coherence | reviews/coherence_review.md | Arithmetic phases, coherent memory, composed queries, cleanup, calibrated angles and native certificates |
| Resources | reviews/resource_review.md | QSVT proof/convention, complete accounting, catalog union, workflow matching, provenance and CPU timing |

The review cycle resolved substantive defects, including reserved search slots
being lost, cached seeds being recompiled, direct count choices being omitted,
query-specific storage being omitted from system totals, stale source caches,
capped timing reports not being saved, and one directed-rounding endpoint bound.
No unresolved correctness defect was identified within the documented review scope.

## Default-accuracy compact QSVT

At requested error 1e-10, the compact filter has order 70 and degree 141. The emitted
circuit uses 141 base preparations, 141 projected phases, and two retained controls.
An interval Banach argument encloses an exact phase solution. Rational/outward bounds
certify the ideal filter and represented phases. Native rotations receive separate
directed interval operator-error bounds. Frozen phase plans are revalidated on use.

The complete integrated range witness uses three records and a complex superposition
of nonempty, singleton and reversed queries, entangled with a reference wire:

| Check | Result |
|---|---:|
| Observed logical full-state error, including discarded-amplitude bound | 7.25400e-12 |
| Complete logical gates | 20,181 |
| Complete native gates | 189,091 |
| Physical wires, including the external reference | 80 |
| Certified total state-error bound | 4.72959e-11 |
| Frozen phase-plan and native-catalog replay | Identical |

The actual controlled-Cuccaro native witness has full-complex error 2.32324e-14.
Evidence is in reviews/coherent_default_witness.json,
reviews/coherent_default_native_certificate.json and
reviews/cuccaro_coherent_native_witness.json. The complete native range circuit was
emitted and interval-certified. No full-state execution of that entire default
native witness is claimed. Smaller complete native range tests execute directly.
These are executable numerical certificates, not proof-assistant verification.

Regenerate the witnesses with:

```sh
.venv/bin/python scripts/generate_compact_witnesses.py --epsilon 1e-10
```

## Matched real-data smoke evaluation

The release comparison uses checksum-verified SOSD Books uint32 and Facebook uint64
sources. Each supplies samples of eight and sixteen records, sampled uniformly
without replacement using seed 42. Original keys, source order, native widths and
32-bit source-ordinal payloads are preserved. These are small source-derived
subsets, not full-source performance experiments or favorable synthetic workloads.

Four primary arms compare separator/learned hierarchies with direct/blocked memory.
The smoke configuration evaluates one candidate per arm, with all omitted proposals
saved. Fanout choices are 2 and 4, precisions 0 and 8, leaf capacity 4, total range
error target 1e-6, and identical compiler and resource caps. The small equal budget
checks executable comparison machinery. It does not establish an optimized winner
for a broader configuration search.

Each selected arm also receives full-ID, level-ID, recursive QSVT, calibrated-prefix
and SelectSwap ablations on exactly the same node spans, methods and coefficients.
Both query operations are attempted. Across the four cases, 96 candidates were
evaluated: 92 completed both operations, while four hit the physical qubit cap.
Those four retained their completed point metrics and explicit range rejection.
In total, 188 operation circuits completed compilation. The earlier theoretical division/trigonometric
range circuit has no measured comparator here. The implemented calibrated reference
uses explicit coherent count selection and certified offline angles.

Representative sixteen-record primary results are:

| Dataset | Arm | Point gates | Point qubits | Range gates | Range qubits |
|---|---|---:|---:|---:|---:|
| Books | Separator, direct | 149,488 | 179 | 404,581 | 290 |
| Books | Separator, blocked | 243,216 | 330 | 592,037 | 441 |
| Books | Learned, direct | 187,968 | 209 | 481,541 | 320 |
| Books | Learned, blocked | 281,696 | 360 | 668,997 | 471 |
| Facebook | Separator, direct | 244,988 | 275 | 690,003 | 482 |
| Facebook | Separator, blocked | 392,212 | 554 | 984,451 | 761 |
| Facebook | Learned, direct | 288,348 | 307 | 776,723 | 514 |
| Facebook | Learned, blocked | 435,572 | 586 | 1,071,171 | 793 |

These are complete native gate totals. The separator/direct candidate is selected
in all four sampled cases. The smoke evidence therefore does not show a learned
resource advantage. All attempted and capped outcomes, proposed configurations,
query workloads, source hashes, classical storage and construction timings are
retained under results/real_release/.

The final benchmark command is recorded in README.md with larger configurable
budgets. A benchmark candidate can be replayed directly:

```sh
.venv/bin/python scripts/replay_candidate.py \
  --candidate results/real_release/books_200M_uint32_8/separator_direct/candidate_0000
```

The release replay reproduced both query circuits' qubits, gate histograms,
depths and query metadata using frozen, revalidated phase plans and native factors.

## Interpretation and reproducibility

Classical storage counts records/models once plus the union of unique materialized
query catalogs. Catalog widths, physical bank padding, duplicated tiles, history
maps and selector costs remain available separately. Circuit-description bytes are
reported separately from dataset/model storage and live qubits.

CPU execution files identify the logical interpreter, machine, query workload,
warmup, repetitions, wall time, verification status and excluded setup. Training,
construction, compilation and answer verification are excluded from timed query
execution. These CPU timings are not hardware throughput or a performance ranking.
No throughput is inferred from gate counts.

Use `.venv/bin/python release.py` to verify the source/evidence
manifest. Completion means the specified coherent implementation, controls and
validation workflow are present. Universal resource savings, large-scale speedup,
noisy hardware execution, device routing and fault-tolerant scheduling remain
separate research and deployment questions.

## Standalone QNAI packaging

The public package and command are qnai. The original source is preserved in
qnai/archives/v0.2.0/source.zip, checked against its archive manifest and original
release hashes. The active implementation includes the automatic precision repair.
release.py checks current evidence against current sources, historical evidence
against its preserved source, and the complete standalone release manifest.
Standalone package checks run in addition to the historical engine suite and are
saved in results/standalone_validation.xml. The complete runtime installs from this
repository without the parent research workspace.

The standalone environment passed **191 tests and eight subtests**, with no
failures, errors or skips. Its quick-start build and frozen point/range replay
passed. A normal wheel was installed into an isolated directory outside the source
tree. Both packages imported from that installation, all seven phase-plan files
were present, and the default degree-141 certificate revalidated. The package
record is results/standalone_package.json.

## Current precision repair

The real-data audit changes neither keys nor topology. All twenty positive fitted
slopes in the four reference snapshots are retained, compared with twenty
underflows at the earlier zero-bit setting. Exact-rank checks and coefficient
error checks passed, and the corrected snapshots round-tripped.

The current integrated range witness contains 22,549 logical gates, 224,163 native
gates and 83 wires including the external reference. Its observed logical state
error is 7.25400e-12 and its certified total bound is 4.72959e-11 at tolerance
1e-10. Certificates are under reviews/precision_fix/. The corrected Books point
probe exceeded the original logical emission cap and retains its explicit
rejection rather than an invented gate total. Resource optimization remains open.

## Crossover benchmark validation

The matched real-data crossover runner passed 233 tests and 8 subtests, including
the existing engine regressions. Fresh small Qiskit circuits match the count-only
backend in native gates, T-count, qubits, native depth and T-depth. Both architectures
and both query types are checked. The real SOSD smoke run completed eight operations
at 1,024 records across Books and Facebook. Resume preserved all completed rows.

See the [benchmark guide](docs/crossover_benchmark.md) for the counting arguments,
saved evidence, validation scope and explicit missing-depth policy. This validates
the runner. The full crossover experiment has not been run.

Interruption tests verify that confirmation stops after Ctrl+C and that a retried
worker discards the previous process's memory-usage sample.

## Certified learned-refinement branch

The final `./run_qnai.sh verify` passed 438 tests and eight subtests. The focused
certificate/search/evidence suite passed 138 tests. The final smoke study completed
all fifteen workers. Logs, exact commands, the three sequential self-reviews and
source identities are in the [certified refinement record](docs/certified_learned_refinement/README.md).

The irregular-prefix cache collision fails on the old implementation and passes
in both insertion orders after repair, including independent expanded and full
symbolic counts. The fresh study checks 516 finite predictions with zero false
gate/qubit intervals. Another 192 analyzed predictions are not empirically checked.
The historical P0 recheck separately validates 206 previously evaluated predictions.

Four small SOSD primary groups complete. Learned 4K layouts save gates and consume
more circuit qubits than tuned exact controls. Fresh strict-cap 1K searches do not
show a learned advantage. The 10K/100K groups are not run under the declared guards.
These are logical resource and host-construction checks, not large statevector
execution or hardware throughput. Query kernels, proof pins and the lock file are
unchanged. Normalized-coordinate execution remains unavailable.
