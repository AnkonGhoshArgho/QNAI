# Resource and reproducibility review

Review date: 2026-12-16.

## Authorship and independent scope

This reviewer implemented primitives.py, the original resources.py, memory.py,
traversal.py, the resident correction additions to shared.py, and their focused
tests. Those components require the other reviewers' independent checks. This
review does not present their author's tests as independent review.

The independent source review covered the other contributors' compact and
recursive QSVT, adaptive snapshot interfaces, planner, benchmark.py, execution.py,
datasets.py, calibrated.py, workload generation, and their integration contracts.
The coherence reviewer separately inspected the primitive/resource interval
certificate and controlled arithmetic. The root reviewer independently checked
memory, traversal, and full circuit integration.

## Findings and resolutions

The following concrete defects were identified during review and resolved:

- A range-only preparation field was accessed when evaluating a point query.
- A binary64 numerical matrix check was insufficient to certify tiny rotation
  errors. Native factors now receive directed decimal interval certificates.
- Repeated floating global-phase additions were replaced by integer pi/8 phase
  accumulation and one bounded final conversion. Paired inverses use the exact
  adjoint of the same frozen synthesized factor.
- Direct-memory configurations accepted compression labels without implementing
  that compression. Such configurations now reject non-RAW compression.
- Capped CPU timing could fail to save its outcome. The final report is now
  written even when every operation is skipped before execution.
- Timing previously lacked a source-freshness and rebuilt-resource check. It now
  checks the frozen implementation hashes when provenance is available, plus the
  rebuilt logical gate and qubit counts.
- Cached dataset verification was not bound to its file. The cache now binds the
  resolved path, device, inode, byte size, modification time, and change time,
  checks official shape/checksum metadata, and checks the file again after
  sampling. A plain metadata dictionary cannot substitute for verified input.
- Taking the maximum per-query storage omitted catalogs unique to another query
  operation. aggregate_storage now takes the union of materialized catalog
  identities, validates shared physical layouts, and counts frozen records and
  models once. Four one-bit records give 7 point-query bytes, 8 range-query bytes,
  and 9 system bytes. Category bit totals are rounded only after deduplication.

Incremental emitter caps, native caps, explicit rejected outcomes, frozen rotation
catalogs, full proposal files, and reproducible replay are present. An unexplored
or capped candidate does not establish global infeasibility.

## Independent mathematical checks

The compact QSP certificate uses an exact rational preconditioner and interval
bounds on the residual and Jacobian. Each reduced phase appears twice, giving the
stated Hessian-entry bound of four. The resulting contraction bound and invariant
box condition imply an exact root. Matching the positive interpolation nodes,
together with odd parity and the declared polynomial degree, determines the full
polynomial. Independent matrix and finite-difference checks agreed with the
implemented Jacobian on small phase sequences.

The projected-phase conversion was derived separately, including its scalar
phase. Its final phase combines the two endpoint phases and the required
(d-2)pi/2 correction. The recursive reference includes earlier lift controls in
its projectors, reverses the actual factor order for adjoints, and retains fresh
physical wires where approximation prevents exact cleanup.

The calibrated reference prepares a uniform prefix by conditional rotations and
Hadamards. Its controlled rotations cancel exactly on inactive branches. Directed
angle enclosures bound each rotation error. The maximum branch bound is valid
because the count branches form orthogonal blocks. The implementation is an
explicit offline length-selector reference and does not claim to execute an older
quantum division/angle-evaluation kernel.

Point output is an arbitrary-target XOR interface. Range output requires zero
initialization and is approximate under the recorded full-state error contract.
Its count uses a widened upper successor and handles reversed and empty ranges.
Record selection remains coherent, including the empty branch. Native certificates
retain global phase and do not align states up to a phase.

## Validation performed

A focused 49-test run passed for memory/traversal, primitives, and shared kernels.
It included mixed adaptive fanouts, unequal precisions, early leaves, local
separator nodes, all tiny thresholds, arbitrary point outputs, inverse execution,
clean private work, raw/prefix/delta caches, binary/count correction, all three
history encodings, and complex coherent SelectSwap execution in the native basis.

A separate 21-test run passed for workflow generation, calibrated preparation,
planner review, and replay. It checked actual measured CPU outcomes, capped
outcomes, unmodified native-width inputs, cache rejection, frozen phase rebuilding,
and deterministic replay. These small fixtures test implementation behavior; they
are not a new large real-data benchmark.

The earlier primitive checks also covered exact modular Cuccaro addition, mixed
widths, arbitrary targets, controls, source preservation, inverse execution,
controlled-H phase, native Toffoli, interval certificates, and corrupted frozen
factors. Supporting sparse state executions compare complex amplitudes without
phase alignment. They complement rather than replace the interval certificate.

## Resource and experiment interpretation

The primary shared kernel selects descriptors and tiles coherently, then uses one
arithmetic kernel per frontier. Its row selection is charged. Prefix caches compare
the common high bits before residuals. Delta caches compare against a widened
query-minus-base value. Temporary cache preparation and cleanup are charged.
SelectSwap is a clean unitary candidate with bank padding and bank workspace
reported. Path, full-node-ID, and level-ID references charge their mapping QROMs.

The planner's gate, qubit, depth, and error metrics come from complete emitted
query circuits. The finite recorded search may choose a separator configuration.
No data-independent learned-index improvement is implied. Classical storage is
bit-packed records, models, and materialized catalogs; Python object overhead,
device memory, and circuit-description bytes are separate concepts.

The matched benchmark uses the same input records and workload, equal evaluation
caps per arm, and frozen-layout ablations. Full source checksums and source-order
sampling preserve real key values and native widths. CPU timings exclude training,
construction, compilation, and verification and identify the logical classical
interpreter. They are not quantum hardware throughput, and gate counts do not
supply hardware throughput.

The certificates concern ideal emitted logical/native gates and binary64 logical
angles, with explicit numerical enclosures. They are executable interval arguments,
not proof-assistant-checked theorems. Device routing, noise, fault-tolerant
scheduling, universal resource superiority, and full-scale hardware execution
remain outside the demonstrated scope.
