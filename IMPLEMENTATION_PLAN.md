# Revision 6 implementation record

The opt-in research additions on `research/certified-learned-refinement` are
recorded separately in [the certified refinement report](docs/certified_learned_refinement/README.md).
They add a repaired compiled identity, bucket-constrained fitting, separator-first
search and exact allocator replay without changing the original query kernels.
Normalized-coordinate execution remains disabled. The report records the fresh
controls, trade-offs and remaining experimental limits.

All required implementation components are now present. The canonical design is
`docs/architecture/architecture_design.tex` and its
component proofs. The earlier coherent reference is preserved under
the original research workspace.

| Component | Implementation | Validation |
|---|---|---|
| Frozen records and arbitrary contiguous trees | model.py, TreeSpec, LayoutSpec, v1/v2 snapshots | Serialization, hash checks, actual topology/coefficients, malformed ownership and certificate rejection |
| Exact fitting and all-threshold coverage | Rational least squares, ties-to-even quantization, plateau endpoints | Gaps, duplicates, unreachable intervals, signed intercepts, 64-bit boundaries |
| Adaptive construction | adaptive.py, construction.py | Data-dependent splits, sibling growth, merges, local fallback, per-node precisions, finite work limits |
| Opt-in provable refinement | qnai/resource_refinement.py, resource_bounds.py, provable_search.py | Complete stage blockers, rescaled widths, direct-QROM formula, disjoint fragment ledger, pre-evaluation certificates, exact acceptance |
| Guarded theory validation | qnai/provable_study.py | Matched real-data arms, source/runtime binding, time/RSS limits, native/coherent preflight, fixed-topology controls and explicit incomplete outcomes |
| Joint resource selection | planner.py | Full emitted costs, caps, recorded omissions, actual-cost refinement, deterministic gate/qubit/depth/storage ties |
| Coherent catalogs and shared arithmetic | primitives.py, shared.py, memory.py | Catalog selection, mixed precisions, invalid prefixes, true inverse and private cleanup |
| Direct and blocked memory | Guarded raw/prefix/delta tiles, binary/count correction, direct and unitary SelectSwap | Padding, duplicate guards, residual comparisons, entangled arbitrary targets and native phases |
| Traversal history | traversal.py | Path, global-ID and level-ID histories including all mapping/cleanup circuits |
| Exact point interface | circuits.py | Arbitrary-output XOR, absent keys, first duplicate, zero payload and inverse |
| Inclusive range interface | circuits.py | Two exact ranks, widened successor, coherent empty/reversed branches, uniform matching records |
| Compact phase-correct preparation | compact_qsvt.py, qsvt.py, packaged phase plans | Interval-root certificate, phase conversion, 141-call default, two controls, full complex state and frozen replay |
| Range references | Recursive cubic QSVT and calibrated.py | Explicit backend selection, coherent count-selected prefix preparation, certified offline angles |
| Native gates and accuracy | resources.py | Frozen seven-T Toffoli, paired adjoints, directed interval rotation bounds, total application error |
| Complete metadata | memory.py, planner.py | Records/models plus union of unique physical catalogs, widths, padding, selectors, circuit bytes and timings |
| Reproducible real-data comparison | datasets.py, workloads.py, benchmark.py | Official checksums, native keys, independent query workloads, four primary arms, frozen-layout ablations |
| Actual execution timing | execution.py | Verified logical execution, repetitions/warmup, limits, explicit CPU scope, no hardware throughput inference |
| Independent cross-review and release | reviews/, scripts/generate_compact_witnesses.py, release.py | Three disclosed reviews, regression suite, default witness certificates, source/evidence hashes |

A finite search is permitted to choose the separator or find no feasible candidate.
No component depends on a favorable synthetic distribution. Small constructed
records test correctness. Real-data performance uses unchanged source samples.
The implementation supports resource evaluation; it does not establish universal
resource superiority, full-source execution, noisy-device performance or a hardware
throughput result. The older theoretical quantum division/trigonometric preparation
is not an implemented comparator. Its absence is explicitly reported, as permitted
by the design, rather than assigned an estimated saving.
