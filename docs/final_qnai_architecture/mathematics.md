# Mathematics and proof scope

## Definitions and contract

Let sorted unsigned keys be K[0:N], with native width w. Payloads stay paired
with their original positions. R(t)=|{i: K[i]<t}|. R(2^w)=N is a widened
sentinel. Other widened words above it have the legacy zero-rank extension.
`contract.md` defines the complete point XOR and zero-initialized inclusive
range-state interfaces. All following interval statements concern valid active
paths. They do not assert equality of internal oracles outside their promises.

A node has sorted local table T of length m and inclusive ownership [l,u].
Ancestors route using lower_bound of child maxima. Equal separators can make
ownership empty. Empty ownership is excluded only from the valid catalog;
its invalid row has zero descriptor, no copied output and clean scratch.
Early leaves retain their prefix, append zero digits, and join the actual
shared terminal frontier. That frontier can contain several original depths.

## Notation

| Symbol | Meaning |
|---|---|
| N, w | Number of records and native unsigned key width |
| t | Widened rank threshold |
| α, β | Inclusive public range endpoints |
| T, m | One node's sorted local table and its length |
| [l,u] | Effective inclusive ownership of a threshold |
| [a,b] | Closed interval of local answer ranks at owned endpoints |
| base, x | Frozen coordinate origin l and local threshold t-base |
| A, B | Unsigned slope coefficient and signed intercept |
| f, F | Per-model and common stage fractional precision |
| ell, M, q | Common coordinate bits, maximum local size, local rank bits |
| G, J | Native instruction count and point-plus-range count |
| Q | Maximum circuit width across point and range, not peak live or physical qubits |

An inclusive range uses R(α) and R(β+1), with a widened successor. Rank endpoint
symbols a,b below are separate from the public range endpoints.

## Ownership theorem and exact specialization

For l<=u, set a=lower_bound(T,l), b=lower_bound(T,u). Monotonicity gives
`a <= lower_bound(T,t) <= b` throughout [l,u]. Both endpoints are attained,
so b-a is the exact span of reachable ranks. Duplicates can skip intermediate
integers. A rank interval of span D has at most D+1 rank integers.

Binary search treats [a,b) as a **key-index search interval**. The answer rank
can equal b. Let d=lower_bound(T,t)-a in [0,D]. Descend bits j of D. The already
set answer bits give h, the multiple of 2^(j+1) below d. Probe
`i=a+h+2^j-1`. Set bit j iff i<b, the key row is valid, and T[i]<t.
If i<b then T[i]<t iff i<R(t), hence iff h+2^j<=d. If i>=b, that candidate
increment exceeds D, so it must be rejected. Induction gives h=d at exit.
There are bit_length(D)=ceil(log2(D+1)) probes. A false/invalid probe still
executes a total comparator circuit and is masked by its valid/in-window flags.

If D=0, rank is a without a key probe. If D=1, rank is exactly
`a + 1[T[a]<t]`: R(t)=a iff T[a]>=t, otherwise the only possible rank is a+1.
This remains true when duplicate keys make other ranks unreachable. The pivot
stage uses a prefix-selected key plus validity bit and reverses its QROM and
comparator. Constant rows have pivot-valid zero. A stage uses this specialized
circuit only if every active exact row has span at most one. Otherwise bounded
binary correction is used; span at most three needs at most two probes.
Both versions remain eligible for full-cost selection.

## Extreme guard

For nonempty K, two reversible predicates are `t<=K_min` and `t>K_max` on the
native low word. An additional high-bit predicate distinguishes widened inputs.
The ordinary path is enabled iff the high bit and both guard flags are zero.
Its active interval is [K_min+1,K_max]. Low-guard rank is zero; high-guard rank
is N. Constants are copied only when the native high bit is zero. The separate
full-word sentinel test handles exactly 2^w. Thus b+1 never wraps at the largest
native endpoint. All-equal data has no ordinary active interval. Empty data
uses the ordinary zero-rank extension without extreme comparisons.

Every stage runs in the static circuit, even when its ordinary-copy predicate
is false. Only copies are masked. All preparation and inverse gates are charged.
On active paths each terminal leaf's owned upper endpoint is at most its last
key, including the rightmost leaf after the guard. Therefore b<=m-1 for a
nonempty reachable terminal leaf. The implementation still computes the actual
endpoint ranks, rather than assuming this reduction. An unguarded alternative
remains legal: guard overhead can exceed the saved probes.

## Learned-window theorem

Let monotone clipped integer p satisfy certified errors
`e_low <= r(t)-p(t) <= e_high` throughout the effective active domain. Define
`L=clamp(p+e_low,a,b)` and `H=clamp(p+e_high,a,b)`.
Clamping is monotone, fixes r in [a,b], and is 1-Lipschitz. Consequently
`L<=r<=H`, `L<=H` on every arithmetic input, and
`H-L <= min(b-a,e_high-e_low)`. The latter is a **sound upper bound**, not
necessarily the exact achieved span. A simple max/min intersection without
clamping can invert on inactive inputs and is not used. Shifted values are
first clipped to [0,m], then to [a,b]; because [a,b] is a subset of [0,m],
these two clamps equal direct clamping to [a,b].

Every compiled stage uses the largest exact span or learned upper bound of its
actual active frontier. Local improvement does not remove a round while another
row blocks the bucket. Descriptor/invalid-row arithmetic is defined and clean
for all low-word bit patterns, including thresholds outside a model promise.

## Local-coordinate and fitter theorem

Freeze base=l, span=u-l, ell_v=max(1,bit_length(span)). For any common ell>=ell_v
and active t, 0<=t-base<2^ell. Congruence and uniqueness in [0,2^ell) imply
`((t mod 2^ell)-(base mod 2^ell)) mod 2^ell = t-base`.
The circuit coherently loads base low bits, copies threshold low bits and
subtracts reversibly modulo 2^ell. Off-domain inputs use this modular extension.
No classical query-time base selection occurs. This is not truncation of an
absolute affine function.

The implemented model is clamp(floor((A*x+B)/2^f),0,m), A>0. For a desired
error interval and rank z, permitted predictions are between
`L=max(0,z-e_high)` and `U=min(m,z-e_low)`; L>U is infeasible. A numerator must
be at least 2^f L when L>0 and at most 2^f(U+1)-1 when U<m. Clipped boundary
constraints are vacuous. Pair constraints propose integer slopes; exact
fixed-slope intercept constraints and full plateau rechecks certify every
returned model. Pair subsampling is only a proposal relaxation, never a proof
of feasibility or infeasibility of the whole model search.

The local fitter translates **all table keys**, including keys outside the
owned interval, and translates the plateau domain. Negative translated table
keys are legal for offline bisect; original unsigned keys remain unchanged in
quantum key QROM. A second check evaluates the resulting model on original
threshold endpoints. Constant-rank plateaus have monotone predictions, so error
extrema occur at their endpoints (keys and key+1, plus domain endpoints).
This certifies all integer gaps, not just training records or sampled queries.
Positive but constant-on-domain predictors are rejected as learned candidates.
The policy leaves width-zero/one exact domains to their training-free kernels.

## Signed and local width proofs

Use F=max f and rescale A'=A*2^(F-f), B'=B*2^(F-f) exactly. A common ell is
the maximum normalized model-domain width of the actual frontier. For all
coordinate bit patterns, not merely active thresholds,
`|A' x+B'| <= A'(2^ell-1)+|B'| = U`.
The signed numerator width max(2,1+bit_length(max U)) contains [-U,U]. B is
loaded in two's complement; modular unsigned multiplication plus addition
therefore represents the exact signed result. Explicit sign testing and floor
by binary shift implement negative-numerator clipping even when F exceeds
the useful numerator width. Shared exact rows have zero numerator/coefficient
and rank endpoints as their errors, independently of other predictor rows.

Let M be the largest active local table size and q=max(1,bit_length(M)).
All local ranks fit [0,M]. The candidate index is less than M+2^r, with
r=bit_length(D)<=bit_length(M), hence below 2^(q+1). It uses q+1 wires with an
explicit zero wire on the upper comparator. Signed error work uses at least
`1+bit_length(M+max(|e_low|,|e_high|))`, so prediction plus signed error cannot
wrap. Terminal local ranks are copied into global rank width before adding
span_start. Every valid terminal descriptor has span_start+m<=N. Bounded correction
returns a local value in [0,m] even off-domain, and invalid descriptors are zero.
The widened sum therefore fits records.q on every descriptor branch. Path digits
retain original widths.

## Complete resource composition

The legacy public point/range builders are unchanged. They call the new forward
rank through a scoped backend adapter. A clean shared stage is U† COPY U, with
no retained workspace. Point invokes its stage once and replays its adjoint
once. Inclusive range invokes it for two boundaries and replays each once.
The integer stage has only X/CNOT/Toffoli, whose logical inverses have identical
histograms. Their fixed native decomposition therefore gives exact stage
multiplicities two and four. Guards and sentinel logic belong to the nonstage
shell and undergo the same complete query inverses. Payload and record QROM,
range preparation and rotation synthesis remain in that shell.

For the supported direct/raw/path/compact kernel:
`G_point=I_point+2 sum C_d`, `G_range=I_range+4 sum C_d`,
`J=I_point+I_range+6 sum C_d`.
I is an actually emitted nonexecuting interface fragment, not an executable
free-query claim. C is an actually emitted bounded integer stage with explicit
physical catalogs. Only the shell contains rotations; it uses the unchanged
application-error allocation. Estimates are made before independent full
symbolic query emission. Every full evaluation must agree exactly in logical
and native histograms, T/T-adjoint totals, width and peak live allocations.

The physical stage plan is shared by emitter and estimator. Its SHA-256 key
covers ordered prefix widths, sparse catalog rows/addresses and declared widths,
result/local/global/control widths, precision, coordinate/base fields, guard,
correction bound, schedule, validity and specialization. Compiler/source/runtime,
records and epsilon are immutable outer context. Nonphysical ownership provenance
is separate; equal emitted plans may legitimately reuse cost. Legacy keys and
proof-source pins remain unchanged. Changed or unsupported pinned kernels return
unknown, never zero cost. The source registry records the implementation reviewed
and tested here; it is not a proof-assistant certificate.

Allocator events replay in order. With W allocated wires and L live allocations,
alloc(n) sets W+=max(0,n-(W-L)), L+=n; fresh(n) sets W+=n,L+=n; free(n) sets
L-=n. Stage macros restore incoming L; inverse replay allocates no wires.
Point/range have separate interface contexts. Q=max(Q_point,Q_range), not their
sum and not the sum of standalone stage widths. Peak live is reported separately
from circuit width. Neither is a physical error-corrected qubit estimate.

## Break-even, caps and limits

If a particular stage has proved constant per-round cost P, a replacement has
O', P', r' versus O,P,r and saves rP-r'P'-(O'-O). Otherwise compare sums of
actual per-probe and nonprobe costs; constant P is not assumed. The current
whole-query difference multiplies a stage difference by six only when its shell
and calling convention are unchanged. Guards can change I and are always charged.

A sufficient strict-cap win is: independently revalidated query/model contract,
complete candidate objective upper bound below reference lower bound, and both
operations' width upper bounds within the common cap. These are separate tests.
Ties use smaller Q then deterministic circuit identity; unknown bounds cannot
certify a win. Exact fallback is retained. Finite candidate/precision/cohort search
is heuristic and establishes neither global optimality nor asymptotic advantage.
Theorems about elementary monotonicity and modular arithmetic are not field-first
novelty claims. Large circuits are symbolically counted, not statevector simulated.

### Approximate preparation cleanup

The new integer rank stages are exactly clean. Compact range preparation is
inherited unchanged and retains its preparation controls. The full-state error
bound includes their departure from the ideal zero-control state. Claims about
range cleanup therefore have that certified epsilon qualification. They do not
turn a finite-error state-preparation circuit into an exactly clean oracle.

The wide local-register control can have more prediction wires than the signed
error workspace. Its extra high prediction bits are provably zero because the
prediction is clipped to [0,m]; copying into the sufficient signed workspace
therefore discards only zeros. This is distinct from truncating an unconstrained
signed result. Both wide and narrow learned controls are explicitly tested.
