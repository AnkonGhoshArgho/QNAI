# Independent coherence and phase review

Status: PASS for the immutable-snapshot interfaces, certified preparation and finite validation scope described below. No general resource advantage or hardware throughput is inferred from this result.

The review examined the rank, point and range composition, coherent memory selection, signed arithmetic, phase convention, native synthesis, private work, and preservation of an external reference. The resource reviewer independently cross-reviewed the shared-arithmetic and compact-QSVT components authored by this reviewer. That review separately checked the nodal Jacobian, interval-root argument and phase-convention conversion and found no correctness issue.

## Interface and cleanup contracts

- Rank has an additional threshold bit. The exact upper sentinel returns the record count, while larger encoded thresholds return zero and retain a zero path. Ordinary traversal records child digits and preserves the query. Separator equality chooses the earliest child, which preserves first-duplicate lookup.
- Point lookup XORs the found flag, first matching global position and payload into an arbitrary output. A missing key leaves that output unchanged. The final record selection and equality check are uncomputed before the rank traversal is reversed.
- Inclusive ranges compute both exact boundaries. The upper successor uses the widened register, including at the maximum key. Reversed ranges are empty. The offset shift and guarded final record load precede boundary cleanup.
- Shared arithmetic loads the selected coefficients, error bounds, maximum rank and span start coherently. Common-precision rescaling is exact. Negative numerators, negative error bounds, clipping, invalid prefixes and partial correction windows were checked. Separator snapshots skip unnecessary predictor arithmetic.
- Raw, prefix-compressed and delta-compressed tiles retain validity masks and clear their caches. Their emitted memory selection, reconstruction and inverse operations are counted. ID-based traversal references also charge their prefix decoding and transition tables.
- Approximate preparation controls use fresh physical wires and remain allocated through rank cleanup. Historical rank inverses therefore cannot act on their leakage. Active flags are cleared while the exact count is still available. External-reference witnesses append fresh wires as well.

## Compact phase-correct preparation

The primary backend now implements the design's compact odd binomial filter, with a strictly positive damping of order epsilon squared. It does not substitute recursive cubic composition for this backend. For requested error `1e-10`, it uses `K=70`, degree 141, exactly 141 base-preparation calls, 141 projected phases, one real-part control and one predicate control. The active flags use a linear suffix-OR construction and are computed and cleared once. The default phase plan is packaged, saved in query metadata and reverified when replayed.

For a nonempty count, the initial support is the next power of two and its good overlap `s` is at least `1/sqrt(2)`. The polynomial is

`P_K(s) = s * sum(j=0..K, binomial(2j,j) * (1-s*s)^j / 4^j)`.

Its omitted positive tail is at most `2^-K` on this interval. For the implemented target `(1-kappa) P_K`, the squared state error is consequently bounded by `2^(1-K) + 2*kappa`. Damping leaves room for stable phase finding while changing the target by much less than the allowed state error.

The phase plan is not certified by plotting a floating-point residual. Symmetric QSP has `n=K+1` reduced phases and an odd imaginary-response polynomial of degree at most `2n-1`. The implementation solves for equality at the `n` positive roots of `T_(2n)`. Directed interval arithmetic encloses the residual and Jacobian at the saved decimal phase centers. A chosen rational preconditioner `C` gives certified upper bounds `beta` for `||C F||_infinity`, `rho` for `||I-C J||_infinity`, and `B` for `||C||_infinity`.

Each reduced phase occurs twice, so every response Hessian entry has magnitude at most four. The Jacobian's infinity-norm Lipschitz bound on a ball of radius `r` is therefore `4*n*n*r`. The verifier checks `rho + 4*n*n*B*r < 1` and `beta + (rho + 4*n*n*B*r)*r < r`. Banach's fixed-point theorem then encloses an exact root. The inverse check makes `C` nonsingular, so the fixed point solves the original nodal equations. Oddness and the degree bound extend equality at these nodes to a global polynomial identity. The default reduced-phase root radius is `2^-200`.

The conversion from the symmetric QSP convention to alternating input/good projected phases includes its scalar phase. The endpoint input phase is combined with the output phase. Directed intervals then enclose both the exact-root uncertainty and conversion to actual binary64 circuit angles. The default filter state-error bound is `4.209739771658815e-11`, and the additional phase-representation bound is `7.460426908236654e-15`. The resulting uniform logical state-error bound is `4.21048581434964e-11`.

The coherent real-part lift preserves the desired positive amplitude. Each projected phase is implemented using a rotation factor and its true adjoint. On the empty branch these cancel at the gate level, even if a native factor has off-diagonal synthesis error. This matters for coherent queries and external entanglement. No measurement or postselection is used.

The explicit `recursive` backend remains a separately labeled reference implementation. Its six-level default profile has 729 base calls, 1,092 phases and seven retained controls. The optional `calibrated` backend instead performs offline interval-certified count-dependent angle generation and charges coherent count selection. It makes no compact-degree claim. Its controlled-rotation convention, count-branch separation and helper cleanup were checked. Directed rounding of its final angle-distance bound was corrected during review.

## Native synthesis

The native compiler's directed interval audit was independently checked. It propagates Clifford+T matrices using outward-rounded decimal intervals, encloses exact binary64 logical rotations with rational Taylor remainders, and bounds matrix differences by their Frobenius norms. Integer accumulation of global-phase units avoids repeatedly rounded phase cancellation. Inverse rotation factors are exact adjoints of the same synthesized factors. A candidate that exceeds its operator-error allowance is rejected.

The complete integrated default-accuracy range circuit contains 20,181 logical gates and 80 physical qubits, including the external-reference qubit. It was actually compiled into 189,091 native gates, including 77,701 T or inverse-T gates and 47,330 controlled-NOT gates. Its interval-certified native operator-error bound is `5.1910313737405734e-12`. Together with the uniform logical bound, the complete circuit has a state-error certificate of `4.729588951723698e-11`, below `1e-10`.

The full default native state was not simulated. The evidence instead combines the uniform logical proof, actual native gate emission and the recomputed native operator certificate. The frozen phase plan and frozen rotation catalog were replayed, producing identical native operation counts and an identical interval certificate. Full evidence, plan contents and source hashes are in `coherent_default_native_certificate.json` and `coherent_default_native_rotations.json`.

## Executed coherent witnesses

The focused compact and recursive suite passed 15 tests and eight subtests. It includes all counts from zero through fifteen at default accuracy, arbitrary active-flag outputs, complex external-reference correlations, empty-branch phase, default degree and controls, frozen-plan replay, rejection of altered phases, cache-isolation checks, true adjoints and historical-scratch allocation. Native compact execution is also tested with complex coherent count branches at a looser requested accuracy.

The actual integrated default-accuracy logical witness uses a complex superposition of a nonempty range, a reversed empty range and a singleton range, entangled with a fresh external reference. Every private wire is included in its expected state. Its observed state difference plus the accumulated discarded-amplitude bound was `7.254000809112983e-12`. Sparse simulation tracks discarded norm rather than silently ignoring it. This witness is saved in `coherent_default_witness.json`.

The register adder was independently compared with the MAJ/UMA construction and modulo-addition variant in [Cuccaro et al.](https://arxiv.org/abs/quant-ph/0410184). Forward MAJ stores the next carry in a source wire. Reverse UMA restores that source and the preceding carry while producing the sum bit. The top bit discards overflow. Zero padding restores shorter-source helpers, and additional coherent controls guard every elementary permutation. An actual native witness uses complex amplitudes over all 512 source, target, two-control and external-reference basis combinations. Its state error, including clean carry helpers, was `2.3232446719401365e-14`. This evidence is in `cuccaro_coherent_native_witness.json`.

All three witnesses and the frozen native catalog can be regenerated with `python scripts/generate_compact_witnesses.py` from the project directory. The generator records the relevant mechanism sources, every packaged phase plan and its own SHA-256 hash. It fails if these sources change during generation.

## Limits of the conclusion

The certificate relies on the stated mathematical arguments and the outward-rounding behavior of the numerical libraries. It is not a proof checked by a formal proof assistant. Phase generation rejects cases for which it cannot establish the enclosure or requested accuracy. The finite witnesses test implemented composition and regressions; they do not replace the component proofs or cover every dataset and configuration.

Correct coherent operation does not establish a speedup, lower total resource use, favorable real-data behavior or hardware throughput. Those questions require complete emitted costs and matched baseline comparisons. The compact phase profile now matches the intended degree and constant-control architecture, while its practical value remains a benchmark question.
