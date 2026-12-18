# Final architecture

## Problem and candidate contribution

QNAI builds a static index whose quantum query can be in superposition. It
returns exact point answers or a coherent uniform range result. Its research
question is whether learned routing/correction reduces **complete emitted logical
resources** against a strong exact index. Classical fitting is permitted offline;
all query-dependent routing, model selection, arithmetic, key access and cleanup
are quantum circuits. This is not quantum training or a transactional database.

The supported contribution is a joint architecture: certified owned rank windows,
coherent local-coordinate prediction, complete-frontier correction schedules and
compiler-bound resource selection under logical-qubit caps. Monotone ownership,
affine prediction, QROM and modular subtraction individually are established or
elementary ideas. Their implementation and resource consequences, rather than
an unsupported field-first claim, are the subject of the evidence.

```mermaid
flowchart TD
    A[Sorted native records and original payloads] --> B[Classical offline topology builder]
    B --> C[Ownership and active-domain certification]
    C --> D[Exact constants, pivots and bounded binary]
    C --> E[Absolute or local positive affine fitter]
    E --> F[All-threshold error certificate]
    D --> G[Canonical physical frontier plan]
    F --> G
    G --> H[Explicit coherent descriptor and key QROM]
    G --> I[Compositional gate and allocation certificate]
    I --> J[Independent complete symbolic point and range emission]
    J --> K[Cap and Pareto selection, exact fallback]
    K --> L[Frozen executable snapshot]
    L --> M[Quantum query and coherent extreme guards]
    M --> N[Path-digit traversal and clean shared rank stages]
    N --> O[Point XOR or two exact range boundaries]
    O --> P[Uniform position state and correlated record lookup]
    P --> Q[True adjoints clear private registers]
```

## Records, topology and ownership

Records are immutable sorted unsigned native words with associated payloads.
Experiments preserve Books uint32 and Facebook uint64 keys and source-ordinal
uint32 payloads. Duplicate positions remain distinct. First-duplicate point
semantics and uniform-over-positions range semantics are explicit.

The existing `TreeSpec`/`LayoutSpec` machinery supports contiguous irregular trees.
Configured fanout is a construction choice, not a promise that every node has
that many children. Path history stores child-selection digits, with each level's
actual width. An early terminal leaf appends zero digits to reach the shared
terminal frontier. Query traversal never dispatches to the CPU.

Each node's inclusive threshold ownership follows ancestor separator decisions.
`final_model.owned_bounds` intersects it with the selected guard's active domain
and computes endpoint ranks by exact bisect on its actual local table. Empty
ownership is unreachable on public queries and gets no active descriptor row.
Padding rows have a defined zero-output extension and clean scratch.

## Strong exact backend

Both unguarded and extreme-guarded variants are selectable. Guards compare the
coherent threshold with the dataset minimum/maximum, return the exact extreme
rank and clean their flags. The ordinary circuit still exists and executes on
all branches; only its output copies are masked. No selected-branch gate cost
is substituted for static circuit cost. Widened range-successor overflow has
its own full-word sentinel, inherited from the original interface.

Exact correction starts at the ownership rank endpoints, not [0,m] by default.
A constant endpoint span needs no key probe. If every active row has span at
most one, the pivot kernel selects one pivot and its validity bit from explicit
prefix-indexed QROM and compares it. Other stages perform bounded binary
correction. Generic binary and specialized variants remain legal competitors;
resource selection pays descriptor, comparisons, additions, validity and inverse.
A single-table flat control uses the same rank/record access and query interface.
It is not a free logarithmic-time RAM oracle.

## Local ranks and learned arithmetic

Local rank, low/high and correction counters use a common stage width sufficient
for every local table, with an extra bit on candidate indices. Global output
and path widths keep their original meanings. Terminal copy-out widens local
rank before adding the selected span_start. A wide intermediate control remains
replayable through `FinalSnapshot.narrow=False`.

A learned row has a frozen positive varying affine predictor, exact integer
coefficients, fractional precision and certified error endpoints. Absolute and
local representations are explicit different schemas. Local base equals the
active owned lower endpoint. Coherent descriptor QROM loads its low bits; modular
subtraction computes a local coordinate under a proved active-domain promise.
Inactive inputs have a finite reversible modular extension. All intermediate
widths bound every encoded coordinate pattern, rather than typical samples.

The fitter translates table values and threshold endpoints consistently, uses
integer slope/intercept constraints and independently certifies original-domain
plateaus. Common fractional precision exactly rescales every coefficient and
intercept before emission. Shared exact rows use zero predictor parameters and
explicit rank endpoints. Their behavior does not depend on a learned mode.
Prediction-plus-error bounds are clamped to ownership endpoints before correction.

One stage currently permits one coordinate cohort, with a common maximum width.
Mixing local and absolute models within that same stage is rejected. Different
stages can use different coordinate modes. An optional narrow/wide two-cohort
execution is **disabled**: no separate controlled two-circuit implementation and
complete validated cost certificate were developed in this bounded final cycle.
An outlier can therefore dominate the common width; it is never discarded.

## Shared physical plan and memory

`final_kernel.stage_plan` is used by emission and estimation. It records actual
sparse physical addresses derived from **ordered** path widths, descriptor fields,
key/pivot rows, declared address/word widths, validity, correction bound/schedule,
coordinate widths, common precision, result/control widths and guard mode.
The SHA identity includes all emitted template inputs under the frozen context.
Ownership/model provenance is retained alongside physical identity.

Descriptor and correction key catalogs cover the actual compiled frontier.
Partitioning them into conceptual leaves does not make coherent selection free.
The final backend uses the existing explicit direct QROM, raw keys, path history,
compact phase-correct range preparation and seven-T exact Toffoli decomposition.
Legacy tile/compression/SelectSwap/ID alternatives remain in their original
interfaces, not silently certified under the new backend. They are outside this
final optimizer's proof and experiment scope.

## Query orchestration and cleanup

Point: reversibly compute exact global lower_bound and path, retrieve the candidate
record, test exact key equality, XOR found/first-position/payload into an arbitrary
answer word, then reverse all preparation. A missing key XORs zero.

Range: preserve both quantum endpoints, compute lower_bound(a) and
lower_bound(b+1) using a widened successor, derive count with a reversed-range
mask, prepare a phase-correct uniform offset state, add the lower position and
retrieve the original key/payload in superposition. Recompute/uncompute rank and
count workspace coherently. Empty/reversed branches remain valid. The public
range outputs require zero initialization. No measurement or postselection is
used. Exact boundary correctness is separate from approximate state preparation.
The inherited compact QSVT certificate and native synthesis budget share epsilon.
A coherent record state is not classical materialization of every matching record.

## Builder orchestration and selection

```text
E0 = finite exact structural/kernel search, at most 16 complete evaluations
freeze the best verified feasible exact parent
E+ = retain E0, exact-only refinement, at most 8 further complete evaluations
L+ = retain identical E0, exact/learned refinement, at most 8 further evaluations
for each proposed frozen candidate:
    certify ownership and all models before QROM construction
    derive the real shared-frontier maxima and physical catalogs
    estimate complete query histograms and allocator events
    record generated/rejected/certified/unevaluated states and reasons
    evaluate selected promising and bounded diagnostic candidates independently
    require exact resource parity and reference query validation
return minimum J among verified candidates within cap
break ties by Q, then deterministic circuit identity
```

The candidate policy covers derived leaf sizes, proportional tree fanouts,
collapsed/split frontiers, exact kernel choices and full-frontier learned refits.
Resource ranking uses the complete compositional J and cap; a bounded beam retains
best gate, low-qubit, exact and learned categories. A learned candidate may remain
an intermediate without winning. Width-zero/one owned domains stay exact rather
than inflating learned counts with pivot-equivalent models. Automatic precision
is chosen by bounded exact fitting, not dataset-name rules.

E+/L+ each charge their common parent construction once. Actual research execution
can share that parent, explicitly disclosed. Diagnostic A1, Flat, absolute-only
and model-removal searches are outside the primary arms and cannot donate free
winners. A production portfolio running both arms would have to pay both searches.
The original policies remain available and historical evidence is unchanged.

## Accounting and operational limits

New certificates are `qnai.final_resource_bounds.v1`; legacy certificates are
rejected in this context. Compiler/source hashes, runtime, records and epsilon
bind the context. Source pins are reviewed after executable parity tests.
An unsupported kernel yields unknown. Clean stage fragments compose with actual
interface shells; ordered allocator replay distinguishes circuit width from
peak live allocations. Complete symbolic queries independently validate every
evaluated prediction. Native depth is only reported when actually streamed or
expanded; benchmark depth is unknown rather than inferred from gate count.

The study runner freezes jobs and traces, uses isolated sequential workers,
retains complete and interrupted attempt records, validates cached complete counts
on resume, and records parent cost, fit/proposal/bound/full-count work, serialization,
RSS scope and cumulative guarded time. Counts are deterministic logical compiler
metrics. Host construction seconds and memory are not quantum runtime or qubits.
`decision.md` chooses the production policy from the completed evidence; heuristic
search does not guarantee a globally optimal tree or learned advantage.

The exact routing/rank/memory scratch and the approximate preparation controls
have different guarantees. The former are exactly uncomputed. The latter are
retained by the inherited compact preparation and are included against ideal
zero controls in its full-state error bound. All range cleanup statements are
subject to that epsilon for the preparation part.

The representation separates `FinalSnapshot.tree` (legacy exact topology) from
`FinalSnapshot.models` (a prefix-keyed frozen parameter overlay). Underlying
legacy `Node.model` fields stay empty, so old kernels cannot silently interpret
normalized parameters. The new physical planner combines that overlay with
ownership to produce actual descriptors. Python model lookup occurs during
classical construction only. At query execution, prefix qubits select descriptor
and key QROM coherently; Python never reads a quantum key or routed node.

Offline circuit construction is serialized within a process. The adapter uses a
scoped patch of the unchanged rank builder, as does the inherited symbolic
counting workflow. Concurrent construction should use isolated processes. The
emitted quantum circuit has no Python dispatch or patch at execution time.
