# Provable resource-aware refinement

This document describes the opt-in provable policy. The reviewed diverse and legacy algorithms remain available. The contribution is a compiler-specific, compositional resource certificate and a search that uses it before full candidate evaluation. It is not a new rank model, QROM primitive, or QSVT algorithm. The elementary bucket lemma alone is not claimed as research novelty.

## 1. Scope and assumptions

Records are frozen, sorted classical constants. Both point and range query execution remain coherent. The supported cost theorem covers the shared-descriptor backend with direct unitary QROM, raw native-width keys, binary correction, child-path traversal, compact phase-correct range preparation, and the frozen native compiler. It includes all inverse operations.

Each input snapshot must satisfy model.py's existing span, ownership, quantized-predictor, all-threshold correction, and width contracts. Fitting and certification remain classical. Point queries XOR into arbitrary answer registers. Range boundaries are exact, while the full range output state, including phases and private leakage, satisfies the unchanged application epsilon.

The first cost model certifies logical instruction counts, native instruction counts, combined T/T-dagger counts, and disjoint gate components. It does not certify a full-operation peak-qubit upper bound, depth, T-depth, throughput, physical error-correction overhead, or another backend. Unsupported configurations are unknown. A full exact evaluator remains mandatory before accepting a layout.

The proof contract pins the reviewed circuit, memory, arithmetic, preparation, traversal and symbolic-counter source fingerprints from bfadd97. A different unreviewed kernel version receives unknown bounds even in a newly created model. Context identities additionally bind records, actual frozen stages, accuracy, installed dependencies and the bound implementation. A source or runtime change during analysis is rejected.

## 2. The actual compiled stage

Let T be a certified frozen tree with maximum edge height H. At depth d, use Snapshot.frontier(d), including zero-digit promotion of early leaves. For d < H, retain only internal nodes. At d = H, retain the promoted leaves. Denote this actual emitted frontier by F_d.

This definition matches shared.py: shared_frontier_rank, not a grouping by a leaf's original tree depth. Unreachable owned intervals, padded digit addresses, internal separators, and all-separator stages are included exactly as in the emitter. Logical unreachability is not used as a free catalog-removal optimization.

For each contributing node v, define the certified schedule bound

\[
\Delta_v =
\begin{cases}
m_v & \text{if v is a separator},\\
\min(m_v,e_v^+-e_v^-) & \text{if v has a certified model}.
\end{cases}
\]

Set

\[
\Delta_d=\max_{v\in F_d}\Delta_v,\quad \max(\varnothing)=0,\qquad
r_d=\operatorname{bitlength}(\Delta_d)=\lceil\log_2(\Delta_d+1)\rceil.
\]

Here bitlength(0) is zero. The equality describes the direct/binary emitter's schedule. It is not an information-theoretic minimum number of comparisons, an average error, or a claim that every query uses the entire certified interval.

### Theorem 1: complete blocker set

For any integer k >= 0,

\[
r_d\leq k \iff \forall v\in F_d,\ \Delta_v\leq2^k-1.
\]

For a fixed frontier, define

\[
B_d(k)=\{v\in F_d:\Delta_v\geq2^k\}.
\]

Every member of B_d(k) must be removed, moved, or reduced below 2^k to achieve k rounds. If every unmodified member retains its bound, addressing all these blockers is sufficient only when every replacement or migrated member also satisfies the threshold.

**Proof.** For any nonnegative integer z, bitlength(z) <= k precisely when z < 2^k. The maximum is below this threshold precisely when every member is below it. Each unmodified blocker violates that necessary condition. Conversely, if all members of the resulting frontier, including newly introduced members, satisfy the threshold, its maximum does too. The empty maximum satisfies every nonnegative target. For r_d = 0 there is no smaller nonnegative target and no negative shift is evaluated. QED.

For bounds [2,3,5,7], the schedule has three rounds. A two-round target must address both 5 and 7. Reducing only 7 leaves the blocker 5 and the same three-round schedule.

Splitting a leaf can change H and move every terminal leaf into a different compiled stage. The theorem does not identify old and new stages by their old prefixes. The implementation rebuilds the snapshot, recomputes ownership, and derives every new frontier and width. Proposed targets are not marked achieved merely because some old blockers changed.

The API reports internal nodes, exact nodes, singleton leaves, and unreachable nodes. It reports transformation feasibility separately. An unsplittable singleton can still be a blocker for a zero-round target.

## 3. Shared width bottlenecks

At a nonempty mixed or learned stage, let f_g be the maximum selected fractional precision. The emitter rescales each model to a'_v = A_v 2^(f_g-f_v), b'_v = B_v 2^(f_g-f_v). A separator has a'_v = b'_v = 0 and errors (0,m_v).

For result width q_d, define

\[
M_A=\max_v a'_v,\quad
M_Z=\max_v\{a'_v(2^w-1)+|b'_v|\},\quad
M_E=\max_v\max(|e_v^-|,|e_v^+|).
\]

The actual widths are

\[
W_A=\max(1,\operatorname{bitlength}(M_A)),\quad
W_Z=\max(2,\operatorname{bitlength}(M_Z)+1),
\]

\[
W_E=\max(q_d+2,\operatorname{bitlength}(M_E)+2),\qquad
W_{\rm desc}=W_A+W_Z+2W_E+2q_d+1.
\]

For an all-separator stage, arithmetic widths are zero and descriptor width is 2q_d+1. An empty emitted frontier has zero descriptor cost.

### Conditional width lemma

With fixed frontier, result width, common precision, and rescaled values:

- W_A <= b iff b >= 1 and every a'_v < 2^b.
- W_Z <= b iff b >= 2 and every numerator bound is < 2^(b-1).
- W_E <= b iff b >= q_d+2 and every error magnitude is < 2^(b-2).

**Proof.** Apply bitlength(z) <= s iff z < 2^s to each maximum, then enforce the stated structural minimum. QED.

These are conditional characterizations, not additive per-model savings. Removing a maximum-f model can change the common precision, rescale every other coefficient, alter descriptor bit populations, and increase its own correction interval. The new policy therefore targets actual rescaled width contributors and recomputes all costs. It never assumes removing a predictor is profitable.

For valid clamped rank models, each error magnitude is at most m_v, and m_v fits the stage's result width. Therefore W_E is exactly q_d+2 whenever arithmetic is present. Smaller prediction errors alone cannot lower that structural minimum. Changing the result width or removing all models so that the separator-only kernel applies can change it. The API distinguishes this floor from an attainable fixed-context width target.

## 4. Exact direct-QROM cost

PreparedQROM keeps immutable integer rows, discards zero-valued rows from its decoder traversal, and records their word population count. For the declared address width, its sparse binary decoder has:

- one_bits: total one bits in all output words;
- zeros: zero-labelled decoder edges;
- roots: first edges below the implicit root;
- edges: all visited decoder edges.

Let tau_CCX be the number of native instructions in resources.py's actual frozen exact Toffoli template. The current template has 15 native instructions, including seven T/T-dagger gates.

### Theorem 2: compiler-specific QROM expression

One direct lookup has native cost

\[
C_{\rm QROM}
=\operatorname{one\_bits}+4\operatorname{zeros}
+2\operatorname{roots}
+2(\operatorname{edges}-\operatorname{roots})\tau_{\rm CCX}.
\]

**Proof.** Each one bit emits one controlled-NOT at the selected decoder leaf, or one Pauli-X if the address has zero width. Each zero-labelled edge temporarily negates its address selector before and after the forward flag computation and again around its inverse, contributing four Pauli-X gates. Each root edge computes and clears a flag with two controlled-NOT gates. Each nonroot edge computes and clears it with two Toffoli gates. These categories are disjoint and exhaust sparse_qrom's direct traversal. Substitute the actual native decomposition for every Toffoli. QED.

All-zero or empty tables emit no gates. No-address tables have zero decoder edges and contribute only their word population count. Declared row/word widths are still validated. Validity bits and sparse addresses enter the row words and decoder normally. A true inverse has the same total native cost. Every invocation and inverse is charged separately.

This is an equality for this direct compiler kernel. It is not a universal QROM lower bound and does not import measurement-assisted erasure costs. T/T-dagger counts are expanded from the same actual template, rather than substituting seven for tau_CCX.

## 5. Complete compositional gate ledger

### Stage partition

For each emitted stage, measure its clean integer fragment under the actual templates. It includes descriptor loading, coherent selection controls, precision rescaling already materialized in descriptors, reversible prediction, clipping, bounds, probes, output copy, and every internal inverse.

Record each forward probe interval from index construction through its local uncomputation. Its true inverse appears once more in the stage's final uncomputation. Let P_d,i be the cost of both occurrences. They are disjoint intervals. Let A_d contain the remaining stage instructions. Then

\[
G_d=A_d+\sum_{i=0}^{r_d-1}P_{d,i}.
\]

The implementation records each interval against the emitter's real marks. It checks the emitted number of intervals against r_d, checks that QROM event intervals do not overlap, and reconciles disjoint component totals with the complete isolated stage.

There is no equal-probe-cost assumption. Query-index additions depend on the bit level, and a removed round can have a different cost from another round. The ledger retains each P_d,i.

### Topology-independent interface shells

For fixed records, widths, compact preparation, epsilon and native compiler, define I_point and I_range as the remaining operation instructions with every shared rank-stage call omitted. These are nonexecuting accounting fragments. They are not presented as answer-producing query circuits.

The point shell includes ordinary/sentinel classification, exact candidate-record QROM, validity/equality, arbitrary-output copy, and its inverse work. The range shell includes both widened threshold wrappers, two ranks' sentinel logic, count/empty/reversal work, compact QSVT, offset addition, global key/payload and validity retrieval, and cleanup.

They are built once per immutable resource-model context, not for each candidate. Their primitive counts depend on N, w, payload width, frozen records, q, epsilon and fixed kernels. They do not depend on tree topology or path width. Path registers themselves require no gates outside stage calls in the supported path traversal.

### Theorem 3: complete operation decomposition

For the supported backend,

\[
G_{\rm point}(T)=I_{\rm point}+2\sum_{d=0}^{H(T)}G_d(T),
\qquad
G_{\rm range}(T)=I_{\rm range}+4\sum_{d=0}^{H(T)}G_d(T).
\]

**Proof.** build_point emits forward_rank once, copies its answer after exact membership, then reverses the private computation. Every clean shared stage therefore occurs once forward and once in the true inverse. The remaining instructions are precisely the point shell.

build_range emits forward_rank for each boundary, retains both paths, then reverses their joint boundary work after result preparation. Each stage occurs in two forward boundary calls and their two true inverses. Compact preparation performs no further rank traversal. All other instructions are in the range shell.

Integer stages contain only exact integer gate primitives. Native instruction count and combined T/T-dagger count are invariant under their true inverse and wire renaming. Isolated-stage allocation changes wire identities but not widths, control counts, table constants, or gate multiplicities. Descriptor/key catalogs and promoted frontiers are rebuilt for the actual candidate, so changed addresses or added stages are included.

All approximate rotations occur in the unchanged compact-preparation shell. Its rotation count and per-factor synthesis allowance depend on q, epsilon and the fixed preparation sequence, not on the number of integer rank gates. Thus changing topology does not silently change native synthesis elsewhere. If another backend violated this invariant, the present theorem would not apply and its cost would be unknown. QED.

For the reviewed default objective, J(T) = G_point(T)+G_range(T), so

\[
J(T)=I_{\rm point}+I_{\rm range}+6\sum_dG_d(T).
\]

The coefficients two, four and six follow actual call/inverse sites. They are not guessed cleanup multipliers.

### Why this is a pre-full-evaluation certificate

The model constructs no complete candidate point or range circuit. It obtains new stage costs from integer fragments and closed QROM statistics, reuses unchanged fragments under exact stage/context identities, and reuses the two fixed nonexecuting shells. The acceptance oracle independently obtains both complete operation costs afterward, through fresh emission or strictly matched frozen profiles. The predictor never reads those profiles. A profile may already exist from another study arm, so "pre-evaluation" refers to the current policy's evaluation call, not necessarily the first emission anywhere in the campaign.

The certificate can rank or reject a local improvement claim before that full evaluation. It does not avoid all classical fitting, catalog construction or stage-template work. Analysis overhead, fragment misses/hits, and full evaluations are reported separately. If this overhead outweighs the saved evaluations, that is a negative experimental result.

## 6. Intervals, strict savings, and feasibility

Every resource interval has integer endpoints [L,U], with a missing upper endpoint representing unknown or unbounded work. For the supported gate ledger, L = U. For unsupported configurations, gate cost is [0,unknown], not zero. Only a public-wire lower bound is currently provided for peak qubits.

### Theorem 4: strict objective improvement

If valid compositional bounds satisfy

\[
L(J(T_{\rm parent}))-U(J(T_{\rm candidate}))>0,
\]

the candidate has strictly fewer objective gates.

**Proof.** J(parent) >= L(parent) and J(candidate) <= U(candidate), so their difference is at least the displayed positive quantity. QED.

An exact verified parent count can supply both parent endpoints. A parent's independent compositional interval can also be used under the same assumptions, and its scope is identified. The proof does not require full candidate evaluation. Actual complete counts subsequently validate every accepted candidate bound; any excluded actual count raises an error.

### Interpretable special case

Suppose a valid old/new stage mapping has r and r' repeated probes, each old probe costs C, r' <= r, every new probe costs at most C+u_C, and all other changed weighted costs are at most u_A. These other terms include added stages, selectors, arithmetic, memory, preparation, outputs and inverses. Then

\[
J_{\rm parent}-J_{\rm candidate}
\geq(r-r')C-r'u_C-u_A.
\]

Consequently (r-r')C > r'u_C+u_A guarantees strict improvement.

**Proof.** Subtract the candidate upper cost r'(C+u_C)+A+u_A from the parent lower cost rC+A and simplify. QED.

This special case applies to one operation, or to consistently weighted complete costs. It is not used when probes differ or stage alignment/overhead bounds are unavailable. The implementation's general certificate uses the complete fragment ledger instead.

A gate certificate is neither a Pareto certificate nor a peak-qubit feasibility certificate. Each operation's native gate cap is checked separately. Since a full-operation peak upper bound is not currently proved, the exact evaluator must check the qubit cap before selection. Equal gate objectives preserve peak-qubit and canonical-identifier tie breaks.

The statuses are PROVEN_GATE_IMPROVEMENT, PROVEN_NON_IMPROVEMENT relative to the stated reference, UNDECIDED, and UNSUPPORTED. Feasibility has a separate status. PROVEN_NON_IMPROVEMENT concerns strictly lower gates only. It does not reject a possible qubit tie improvement or all descendants.

## 7. Search policy and guarantees

The opt-in policy retains the diverse policy's initial structural seed families and multiple-parent coverage. It adds coordinated blocker refits, collapses and exact repartitions, together with actual-width contributor changes. Internal or unsplittable blockers remain visible even when a particular action cannot handle them.

Targets are ordered using actual complete old-stage probe costs. Every proposed snapshot is rebuilt and certified, and every new stage is recomputed. Old target satisfaction is never assumed from an edit. A bounded lookahead prioritizes certified savings and preserves regular structural exploration, including undecided and non-improving intermediates. It does not force learned placement.

Proposal, model-fit, bound-analysis, full-evaluation, worker-time and resident-memory limits are explicit. Duplicate structures do not consume a second full-evaluation slot. A cache hit for an identical frozen full candidate still occupies its scientific candidate-evaluation slot. All statuses and reasons are retained.

Selection always uses the original full evaluator and original objective/caps. If a feasible matched fallback was successfully evaluated and included, the selected gate objective cannot exceed it. No guarantee compares this finite search with diverse at the same finite budget. No global optimum, whole-subtree pruning, universal advantage, lower height, or lower peak qubit use follows.

## 8. Verification and worked evidence

The test suites cover exhaustive tiny bucket/frontier domains, mixed/internal/exact/singleton blockers, stage migration, precision rescaling, independent expanded QROM and stage-native parity, whole-query ledger reconciliation, adverse overheads, unknown kernels, source binding, cap rejection, deterministic search, and coherent reference-entangled point/range witnesses.

The small real-data study keeps native keys, payloads, sampling/query seeds, compiler, epsilon and resource caps matched. It compares balanced separator, diverse, provable, and a separator-only adaptive control. Fixed-topology model removal is a separate diagnostic, not a tuned independent baseline.

The final machine-readable worked certificate and study summary are linked from ../provable_resource_refinement/README.md. They identify actual statistics, predicted savings, full-count validation, and limitations. Constructed mathematical examples supply no performance evidence.

### Real-data worked certificate

The committed [certificate](../provable_resource_refinement/evidence/pilot/worked_certificate.json) concerns a Facebook 4K, fanout-128 separator-only refinement. Its parent is a search intermediate, not the balanced separator. All sixteen terminal leaves have correction bound 250. Their eight-round schedule cannot meet a six-round target unless every leaf with bound at least 64 is addressed. All sixteen are blockers.

Repartitioning each into 64 children replaces that terminal stage with an internal separator stage whose bound is 63, plus a new terminal stage whose maximum leaf bound is four. The new schedules have six and three rounds. The original terminal frontier and its prefix width are not reused.

The complete integer-stage costs are:

| Stage | Parent native gates | Candidate native gates |
| --- | ---: | ---: |
| Root | 97,494 | 97,494 |
| Depth one | 10,959,890 | 2,143,042 |
| New terminal depth two | absent | 4,230,132 |
| Stage sum | 11,057,384 | 6,470,668 |

The fixed shell sum is 1,846,716. Thus the pre-evaluation objectives are 1,846,716 + 6(11,057,384) = 68,191,020 and 1,846,716 + 6(6,470,668) = 40,670,724. The certified saving is 27,520,296 gates, including the added stage and every inverse. Full independent counts match both intervals exactly.

One actual direct key-QROM access has one_bits = 289, zeros = 16, roots = 1, and edges = 30. Its native cost is 289 + 4(16) + 2(1) + 2(30-1)(15) = 1,225. This is the decoder formula, not a fitted coefficient.

The candidate's peak qubits increase from 556 to 568. That result is checked by the full evaluator and was not certified by the gate bound. The balanced separator objective is 55,817,520, which is a separate comparison. This example is a profitable separator-tree transformation and not evidence of a benefit from learning. It is not the final best candidate in that case.
