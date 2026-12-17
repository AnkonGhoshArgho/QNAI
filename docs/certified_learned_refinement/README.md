# Certified learned refinement

This research branch starts at e8d63efbfc437c887c4954a7470a14cd4ab2aa8a. The predecessor's v1 fragment identity is unsound for some valid irregular trees. Its finite pilot checks do not establish universal cache correctness. Historical evidence remains unchanged; the v2 repair and subsequent experiments are recorded separately here.

The [proof and algorithm record](proofs.md) separates supported guarantees, finite-search heuristics and the disabled normalized-coordinate backend. The completed evidence is interpreted in [results.md](results.md), [decision.md](decision.md) and the three successive [self-reviews](review.md).

## P0: compiled identity repair

The provided eight-record trees have width vectors (2,1,1) and (1,2,1). At depth two they share semantic frontier nodes and total prefix width three, while their encoded addresses are (0,4) and (0,2). The old identity collides. Independent emitted stage costs are 2,779 and 2,631 native gates. Reusing the wrong stage changes the combined objective by 888 gates. The preserved [before](evidence/collision_old_both_orders.json) and [after](evidence/collision_audit.json) records include both insertion orders, independent complete point/range counts, expanded native histograms, cache statistics and mismatch diagnostics. These constructed records are correctness evidence, not performance datasets.

The v2 compiled identity separates semantic node identity, physical catalog identity and immutable compiler/query context. It contains the ordered prefix-width vector, actual terminal behavior, result/key/copy-control widths, shared precision, arithmetic and descriptor widths, correction bound, exact descriptor/key catalog digests and their declared address/word widths, and the supported kernel parameters. Encoding calls the emitter's own _prefix_value helper. PreparedQROM supplies the same canonical physical table identity as the memory kernel. Fragment emission checks every actual memory event against the predicted physical catalog identity and width.

**Identity sufficiency.** Assume SHA256 collision resistance and the verified immutable direct/raw/binary/path/shared compiler context. Equal compiled identities imply equal ordered addressing, declared widths, actual encoded descriptor/key rows, common precision, arithmetic specialization, correction schedule, result-copy controls and terminal behavior. These are every branch and constant input to the pinned shared_frontier_rank templates. Therefore the templates emit equal logical/native histograms under wire renaming. The complete-operation decomposition then gives equal gate contributions for a reused fragment. Node diagnostics, target buckets and proposal metadata do not enter this resource identity. The broader context binds records, compiler sources, dependency versions and accuracy. Equal semantic spans or equal total prefix width alone are insufficient.

This repair does not change the quantum kernel or its protective source pins. New bounds, savings certificates, fragment contexts and search reports are explicitly versioned. Legacy bound artifacts cannot be promoted to new certificates. Candidate checkpoint/export source identities change with the implementation, so stale proof artifacts are rejected. Existing full-circuit profile caches already bind complete frozen roots and ordered path widths and remain valid only under their own unchanged strict circuit identity. Historical certificates are not silently relabeled.

The regression suite tests both cache insertion orders, repeated-stage reuse, exact full operation histograms, mixed learned/exact trees, promoted early leaves, duplicate-owned/unreachable branches, non-power-of-two fanouts, deterministic irregular trees, and expanded native stage parity. New compiled-cache hits compare the full compiled projection again and fail closed on disagreement. Unsupported kernels retain unknown bounds.

## Implementation sequence

P0 is a separate correctness commit before search changes. Subsequent commits address separator-first learned optimization, bucket-constrained fitting, allocator accounting, bounded construction, and a cold-cache real-data study. No learned selection or favorable performance is required. Local coordinate prediction will remain disabled unless its entire coherent kernel and all-threshold contract can be proved and independently tested.

## P1: opt-in separator-first search

The certified-learned policy leaves diverse, legacy and corrected provable available. Its total full-evaluation budget includes fallback and separator construction. By default half is reserved for exact layout construction and the remainder for subsequent learned/mixed optimization. Proposal, fit and bound limits apply to the entire run. Unevaluated separator lookahead is explicitly deferred at the phase boundary rather than silently consuming the learned allocation.

Each later generation freezes its current beam, targets the actual emitted frontier and every blocker in a requested bucket, and certifies the resulting frozen models. At least one available learned intervention receives a diagnostic full-evaluation opportunity per generation. Final selection still uses actual gate/qubit caps and never requires a learned winner. Exact alternatives remain eligible. Newly evaluated learned and exact parents can enter the next generation. Pareto and learned/exact parent diversity keep useful intermediates available.

The fixed-topology mode accepts an explicitly frozen parent, charges its evaluation, and changes only model placement and coefficients. An independent post-parent exact refinement can start from the same parent with the same additional budget. Parent construction cost must be disclosed separately and included in end-to-end comparisons. Frozen candidate identity includes actual coefficients and ordered path widths, so alternative fitted models on the same TreeSpec do not collide. Existing snapshot serialization independently rechecks the all-threshold certificate.

ProvableSearch's override does not populate the inherited resource_groups map. Its inherited filtered bottleneck iterator is consequently empty. This is now explicit in the new policy's report. The new policy uses complete compiled-stage cohorts and coordinated transformations, rather than claiming that filtered inherited families were evaluated.

## P2: exact bucket-targeted coefficient constraints

The opt-in bucket fitter uses the existing absolute-coordinate Predictor format and coherent arithmetic. For fixed fractional precision f and requested errors e_low,e_high, at each true-rank plateau endpoint x with rank z it sets L=max(0,z-e_high), U=min(m,z-e_low). If L>U the request is infeasible. Otherwise clipping permits exactly these necessary and sufficient conditions: A*x+B >= 2^f*L when L>0, and A*x+B <= 2^f*(U+1)-1 when U<m. The other inequalities are vacuous at a clipped boundary.

**Constraint proof.** For 0<L<=m, a clipped floor is at least L precisely when its integer numerator is at least 2^f*L. For 0<=U<m, it is at most U precisely when the numerator is below 2^f*(U+1). Integer strictness gives the minus one. True rank is constant between plateau endpoints, while A>=0 makes the clipped prediction monotone, so error extrema occur at those endpoints. Thus endpoint verification covers every integer in the owned domain, including gaps and duplicate plateaus.

For fixed A the lower constraints give B>=max_i(2^f*L_i-A*x_i), and the upper constraints give B<=min_j(2^f*(U_j+1)-1-A*x_j). Every lower/upper pair imposes an exact rational inequality on A. Intersecting these inequalities with positive integer A yields an integer slope interval. A feasible interval of integer B then provides a witness. The implementation uses Python integer division, not floating-point feasibility. If the pair budget is exceeded, a deterministic subset supplies only necessary slope restrictions. Full endpoint/intercept verification and the independent existing Predictor.certify still apply to every returned witness.

The bounded search tries derived precision and asymmetric-error alternatives, small-width/power-of-two slope choices, and signed-intercept alternatives. It prioritizes structural width and descriptor-population candidates as a heuristic. The complete stage ledger decides net cost after joint insertion, including common-precision rescaling and the transition from exact-only to mixed arithmetic. No global optimal fit or global infeasibility is claimed when this candidate set fails. Original regression and slope-underflow behavior remain unchanged. The bucket policy explicitly selects precision, uses positive coefficients, and rejects constant true-rank or prediction domains. It does not advertise constants as successful learned routing.

Frozen bucket candidates retain the old absolute arithmetic meaning. Their explicit per-node chosen precisions and fixed numeric coefficients are stored in the existing frozen snapshot schema, with bucket-policy provenance in LayoutSpec. Snapshot.from_dict independently validates every certificate. No new coefficient interpretation or kernel source pin is introduced.

### Local-coordinate feasibility

For a node owned interval [b,b+s], an active local numerator can be bounded by A*s+abs(B_local), instead of A*(2^w-1)+abs(B_absolute). If s<2^ell and the active ownership invariant is proved, the ell-bit modular difference of the low bits of t and b equals t-b exactly. A new kernel therefore need not always perform a full native-width subtraction. It must coherently select the base, prove the active-domain invariant and define wrapped/inactive inputs and cleanup. A stage still follows the largest selected local width, and one broad interval or unnormalized branch can remove the width saving. The existing emitter evaluates absolute thresholds on every physical catalog branch. Simply substituting a narrow local bound in that kernel would be unsound.

Consequently this branch does not enable a normalized-coordinate kernel or claim savings from it. Its implementation would require a separate proven reversible interface, explicit base selection and any required guards, signed or modular subtraction analysis, independent phase/cleanup tests and new reviewed source pins. The full threshold remains live for routing and exact key comparisons. Algebraic recentering used offline to reason about coefficients does not imply a free online subtraction or a peak-qubit reduction. Absolute and normalized execution are therefore not presented as an experimental ablation.

## P3: exact allocator composition

For the pinned backend, stage fragments now record internal allocation/free events after their input wires are allocated. Interface allocation skeletons preserve actual path widths and contain clean stage holes. They are cached only at identical height and ordered path widths within the same immutable record/compiler/accuracy context. The stage holes execute no query gates and are not claimed as executable answer circuits.

Let W be total circuit logical width and L the number of live allocated wires. An ordinary allocation of n wires changes W by max(0,n-(W-L)) and increases L by n. A fresh allocation changes both by n. A free decreases L by n and leaves W unchanged. Replay these exact events in program order, substituting each clean stage's internal trace at its actual call. Every stage macro must restore L to its entry value. Full inverse instruction replay allocates no new wires and is not multiplied into the allocation schedule.

**Allocator theorem.** Initially W=L=0. The emitter's available-pool cardinality is W-L. Its ordinary allocator uses the smallest available wire IDs and adds exactly the deficit, while its fresh allocator always extends the circuit. Thus the displayed transitions match Emitter.alloc, alloc_fresh and free by induction. Template allocation requests depend on widths, not numerical wire IDs. Replacing clean stage holes with their actual event traces therefore reproduces complete circuit width and peak live allocation, including retained paths and fresh QSVT controls. These are logical resources, not physical fault-tolerant qubits. Neither the sum nor the maximum of isolated stage widths is used.

Gate and qubit intervals are checked against complete independent emission. Per-operation caps use their own widths and gate totals; the workload peak is a maximum. Feasibility can now be proved when all upper bounds satisfy caps, or disproved when a lower bound exceeds one. Full evaluation remains required before final acceptance. Cap-aware scheduling prioritizes certified feasible candidates and retains minimum-gate, minimum-qubit, exact and learned parent options. The parent beam must have at least four slots to preserve those categories. A regression caught and repaired truncation of the learned category when qubit diversity was added.

## P4: bounded resource-analysis retention

The new policy caps its reusable full fragment cache at 32 entries and 50,000 total frontier rows with deterministic LRU eviction. The default ResourceModel remains unbounded for compatibility with earlier policies. Eviction discards an optimization, never a changed contribution: the fragment is recomputed from the complete compiled identity when needed. A fragment larger than the row allowance is used for its current analysis and then evicted.

Current candidate plans are regenerated even on cache hits, while resource templates are reused only at proved-identical compiled inputs. This avoids stale semantic node diagnostics when two semantic frontiers compile identically. The model passes its freshly built plan to the emitter-backed fragment analysis to avoid one repeated catalog construction.

The new search keeps compact cost/identity/stage records and a deduplicated registry instead of retaining full frontier diagnostics in every candidate bound. Full certificate hashes remain references to the original pre-evaluation proof; compact displays do not pretend to contain every original diagnostic field. Frozen replay inputs contain explicit tree, chosen coefficients, configuration and correction caps. Evicted candidate object graphs are rebuilt and independently certified before reuse, with a circuit-identity equality check. Active beam and pending snapshots remain available.

Intermediate checkpoint writes omit the large shared stage registry, which is included once in the final result. Timing counters expose audit serialization, allocator analysis, stage emission and cache behavior. Fitting, endpoint verification, full catalog hashing and changed integer-stage emission remain real work. This is not a constant-time analytical oracle, and the cache limits do not prove a total-process RSS bound. Worker RSS/time guards provide the external limit. Cold construction timing is measured with isolated caches per arm in the new study.

## P5: declared campaign and commands

The new certified-study command reuses the existing guarded worker, source verifier, sampler, immutable profile cache, query validators and operation counters. Each arm/repetition starts with its own empty operation-profile cache. Within-arm identical profiles may be reused and still consume a scientific full-evaluation slot. A resumed partial arm is marked noncold. All source/runtime/settings checks remain active. Complete query evaluation remains separate from stage/shell prediction.

The declared main cases are both datasets at 1K/fanout 16 and 4K/fanout 128, then 10K and 100K/fanout 128 if earlier checks and time permit. The alternative 1K/fanout 128, 4K/fanout 16 and larger fanout-16 cases are deferred under this campaign budget. This choice is made before observing new-policy real-data outcomes. Native keys, original uint32 ordinal payloads, seeds 42/43, 64 point plus 64 range reference queries, leaf capacity 16, epsilon 1e-10 and direct/raw/binary/path/compact semantics remain matched.

Arms are balanced separator, reviewed diverse, corrected one-step provable, independently adaptive exact, fixed-topology learned insertion, an equal post-parent-budget exact refinement, and certified-learned. Diverse/provable/adaptive-exact/certified-learned each have 16 total full-evaluation slots including fallback. The latter two share the same separator-phase allowance and three refinement steps. Insertion and post-parent exact controls each receive eight additional slots including the charged parent, and explicitly report the parent's sixteen-slot construction cost. They are attribution diagnostics, not sixteen-slot end-to-end competitors.

At 1K, extra arms compare one versus three steps at identical total budget and regression versus bucket fitting. Fresh cap-constrained adaptive-exact, insertion, post-parent exact and certified-learned constructions use the balanced separator's actual peak logical width. A gate-only scheduling ablation retains the same final cap. A second isolated cold timing repetition covers adaptive-exact and certified-learned on the first dataset's 1K case. These timings include construction and remain host measurements, not hardware query throughput.

The initial new campaign permits 1,800 seconds, 120 seconds per worker and a 4 GiB sampled RSS guard, separate from development/tests and the frozen P0 historical recheck. A bounded resume increased the cumulative allowance to 1,980 seconds to finish a corrected-control timeout from its checkpoints. Actual cumulative study wall time was 1,913.14 seconds, plus 717.05 seconds for the P0 historical recheck. Optional larger groups need at least three worker allowances remaining and earlier mandatory primary workers completed. This is a scheduling guard, not a mathematical runtime estimate. Any incomplete group is excluded from favorable comparisons and retained with its explicit outcome. No large statevector simulation or dataset download is used.

~~~sh
./run_qnai.sh verify

PYTHONPATH=. .venv/bin/python -m scripts.audit_stage_identity \
  --output runs/stage_identity_check.json

./run_qnai.sh certified-study --smoke \
  --candidate-budget 4 --post-parent-budget 3 \
  --time-budget 300 --case-timeout 60 --max-rss-gb 4 \
  --output runs/certified_smoke

./run_qnai.sh certified-study \
  --cases 1000:16 4000:128 10000:128 100000:128 \
  --ablation-cases 1000:16 --cap-cases 1000:16 \
  --candidate-budget 16 --post-parent-budget 8 \
  --proposal-limit 128 --bound-analysis-limit 128 \
  --model-fit-limit 1000000 --steps 3 --timing-repetitions 2 \
  --time-budget 1800 --case-timeout 120 --max-rss-gb 4 \
  --output runs/certified_learned_pilot
~~~

Resume by repeating the exact scientific settings and replacing --output with --resume. Only the cumulative wall allowance can increase without changing identity. A separate worktree can use the locked environment from the original checkout by setting QNAI_PYTHON. Full datasets, sample arrays, operation caches and bulky local checkpoints are not committed.

The completed study used the frozen application sources at d22ac1731ddc4b98e8eb36cecba2359fce7a7a33. Later changes in this branch concern evidence tools, tests and documentation. Application/compiler hashes still match the study, so the final branch can resume it without relaxing source guards.

~~~sh
PYTHONPATH=. .venv/bin/python -m scripts.analyze_certified_study \
  runs/certified_learned_pilot --output docs/certified_learned_refinement/evidence/pilot

PYTHONPATH=. .venv/bin/python -m scripts.audit_model_removal \
  runs/certified_learned_pilot --output docs/certified_learned_refinement/evidence/model_removal.json

./run_qnai.sh certified-study \
  --cases 1000:16 4000:128 10000:128 100000:128 \
  --ablation-cases 1000:16 --cap-cases 1000:16 \
  --candidate-budget 16 --post-parent-budget 8 \
  --proposal-limit 128 --bound-analysis-limit 128 \
  --model-fit-limit 1000000 --steps 3 --timing-repetitions 2 \
  --time-budget 3600 --case-timeout 120 --max-rss-gb 4 \
  --resume runs/certified_learned_pilot
~~~

The exporter preserves all completed proposals and separate incomplete/interruption audits, validates every available finite prediction against its full checkpoint, and refuses mixed source/runtime evidence. Its compact JSONL archives use lossless identifier references. `restore_rows` in scripts/analyze_provable_study.py reconstructs them with identifiers.jsonl.gz. Coverage explicitly lists never-completed groups. The final smoke command completed all fifteen workers. The final focused suite passed 138 tests, and the full verify command passed 438 tests and eight subtests. Logs are in [evidence](evidence).
