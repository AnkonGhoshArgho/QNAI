# Supported guarantees and finite search

This document concerns static, sorted classical records and coherent quantum queries. Offline construction and fitting are classical. The supported resource certificate is conditional on the pinned direct-access, raw-key, binary-correction, path-traversal, shared-stage and compact phase-correct QSVT backend. Source hashes and immutable data/runtime identities are checked before reuse. Other backends have unknown resource intervals.

## Query semantics

The existing frozen `Snapshot` and `Predictor` contracts remain authoritative. Point queries return the first matching duplicate and XOR the result into an arbitrary output. The threshold interface includes a widened sentinel and invalid encodings. Inclusive range queries compute exact lower and upper rank boundaries, handle empty and reversed intervals coherently, and prepare the matching-position/key/payload state within the requested full-state error. True inverse operations clear private work. The new search inserts only independently certified frozen models and does not introduce measurements, resets, postselection, query-time CPU routing or a free memory oracle.

Large resource circuits are counted symbolically. Reference checks on real workloads validate exact classical query contracts. Small expanded/native and reference-entangled tests exercise phase, arbitrary-output and cleanup behavior. Neither counting nor reference checking is a simulation of an entire large quantum query.

## Shared correction and complete gate cost

For a frontier node with local table length `m`, its correction bound is `m` when exact and `min(m,e_high-e_low)` when learned. At actual compiled depth `d`, including promoted early leaves at terminal depth, let `Delta_d` be the maximum of these bounds. The emitted number of correction rounds is `bit_length(Delta_d)`. Reducing one node's error cannot remove a round while another node remains at or above the target threshold `2^k`.

Let `G_d` denote one complete clean stage, including descriptor selection, reversible prediction, key selection, correction and cleanup. The pinned interfaces satisfy

```
G_point = I_point + 2 sum_d G_d
G_range = I_range + 4 sum_d G_d
J       = I_point + I_range + 6 sum_d G_d.
```

The interface shells `I_point` and `I_range` are obtained from nonexecuting stage-hole templates, not assumed free. Their gate histograms are topology independent within the verified record/query context. Allocation shells are separately topology dependent. Every stage and shell is actual template accounting. A candidate estimate is not a full candidate query count, but changed stage templates and catalogs can still require substantial classical work.

The v2 compiled-stage identity includes ordered prefix widths and exact encoded physical catalog inputs. Equal identities under the verified context imply identical branch decisions and constants supplied to each pinned stage template, hence equal resource histograms under wire renaming. The claim is conditional on collision resistance of the canonical SHA256 digests. It does not identify semantically similar nodes with identical circuits. The collision regression and independent expanded counts are documented in [README.md](README.md).

## Bucket-fitting constraints

For `p(x)=clip_[0,m](floor((A*x+B)/2^f))`, a desired error interval is equivalent to `L <= p(x) <= U`, where `L=max(0,z-e_high)`, `U=min(m,z-e_low)` and `z` is the true local lower-bound rank. Reject `L>U`. With integer numerator, the exact constraints are

```
A*x+B >= 2^f L                 if L>0
A*x+B <= 2^f (U+1)-1           if U<m.
```

The omitted inequalities are vacuous because of clipping. Rank is constant on each integer plateau and a nonnegative-slope predictor is monotone. Its endpoint values therefore bound every prediction on that plateau. Duplicate keys and gaps are included in the plateau construction. Every returned witness is checked against all endpoints and independently re-certified by `Predictor.certify`.

For fixed `f`, each lower/upper pair implies an exact integer interval restriction on `A`. For a proposed `A`, intersect all lower and upper bounds on `B`. The implementation searches positive varying models. If pair processing is capped, a sampled pair set supplies necessary restrictions only. It never proves full feasibility. Full intercept and endpoint checks remain mandatory. Failure of a bounded precision/coefficient search is not a proof that no useful affine model exists.

Coefficient width, signed numerator width, shared rescaling precision, descriptor population and correction rounds all affect cost. Fitting targets bucket crossings, but the actual full stage ledger decides whether a cohort saves gates. A low-error model can still increase total gates or qubits. A varying, heavily clipped affine map can behave like a pivot or threshold encoding. Such a model is not evidence that distribution learning outperforms an exact separator representation.

## Exact allocator replay

Let `W` be total circuit logical width and `L` live allocated wires. The free-pool size is `W-L`. An ordinary allocation of `n` wires gives `W'=W+max(0,n-(W-L))` and `L'=L+n`. A fresh allocation gives `W'=W+n`, `L'=L+n`. Freeing `n` wires leaves `W` unchanged and gives `L'=L-n`. By induction these transitions reproduce the pinned allocator's pool cardinality, fresh extension and peak liveness.

Each stage trace excludes its public input allocation and must restore entry liveness. The interface skeleton contains actual path widths, retained rank/path registers and preparation controls. Substitution in program order therefore reproduces complete circuit width and peak live allocation. Appending inverse instructions makes no allocation request and is not another scratch allocation. The proof relies on width-dependent allocation requests and the pinned emitter. Wire indices affect neither these requests nor template gate counts.

Gate and circuit-width intervals are exact for this backend. A per-operation upper bound below its cap proves feasibility. A lower bound above a cap proves infeasibility. Unknown intervals prove neither. Workload peak is the maximum of point and range widths, not their sum. Logical width, simultaneous live allocation, physical fault-tolerant qubits and hardware throughput are different quantities. The last two are not measured here.

## Separator-first search

```
evaluate balanced exact fallback
spend the declared separator allocation on exact structural alternatives
retain gate/qubit Pareto, best exact and best learned feasible parents
for each of the declared finite generations:
    freeze current parents and recompute actual compiled frontiers
    prioritize expensive key-QROM stages
    identify every blocker for each smaller correction bucket
    fit certified coefficient alternatives jointly on required blockers
    analyze complete changed stages and actual allocation composition
    interleave exact structural refinements and learned interventions
    use reserved diagnostic learned opportunities when available
    fully count candidates within the remaining total budget
    reject cap-infeasible final selections and refresh parents
return the actual lowest-gate feasible candidate, retaining exact fallback
```

Proposal, fit, bound-analysis and full-evaluation limits apply across phases. A fixed-topology intervention accepts the optimized exact parent and alters only models. An equal post-parent-budget exact control starts from the same parent. Both diagnostics must charge the parent construction separately. The independent mixed-versus-exact comparison includes initial construction in each arm's total budget.

This is a deterministic heuristic with sound candidate certificates. It is not complete search, optimal partitioning, optimal fitting or a guaranteed learned improvement. Some coordinated structural actions rebuild exact subtrees. Later generations can insert models again, but the policy does not enumerate every mixed edit preserving all existing models. Only feasible fully evaluated candidates enter the parent beam. Infeasible learned candidates can receive diagnostic evaluation but are not retained as parents under a strict cap. Finite budget and parent restrictions can miss useful descendants. Rejection and unevaluated outcomes remain in the audit.

## Disabled normalized coordinates and scalability limits

A local-coordinate numerator may need only `A*s+abs(B_local)` over an owned interval `[b,b+s]`. Choose `ell` such that `s<2^ell`. For an active threshold in that interval, `((t mod 2^ell)-(b mod 2^ell)) mod 2^ell = t-b`, since the difference belongs to `[0,s]`. Thus a correctly proved kernel could use a narrow modular subtraction. Full native-width subtraction is not inherently necessary.

Coherent execution must still select the base, establish the active ownership invariant, define inactive and invalid branches, retain a shared safe width and uncompute the selected base/subtraction. One broad owned interval can force `ell=w` for the entire stage. The original full threshold remains live for exact comparisons. These costs and semantics are not covered by the existing absolute-coordinate kernel. Narrowing its accumulator using an active-domain local bound without changing the implemented arithmetic would be unsound. Normalized execution is disabled and no normalized ablation is reported. The modular identity establishes a possible implementation route, not verified gate or qubit savings.

The new policy bounds retained full fragments and evicts inactive candidate object graphs with certified replay. Compact stage registries are written once per final arm. Endpoint fitting, full catalog hashing, source validation and changed-fragment emission still require work. The global fit/proposal limits and worker RSS guard bound the experiment, but there is no proved sublinear construction cost or total-process memory theorem. Direct QROM retains explicit data-dependent gate costs. A shallow tree does not by itself imply fewer quantum gates or physical latency.
