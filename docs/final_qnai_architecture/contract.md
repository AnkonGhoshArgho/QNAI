# Frozen query contract

The final kernel is an opt-in static-snapshot backend. Legacy kernels and their
proof-source pins retain their original meaning. Records have unsigned native
keys and payloads. Construction and fitting are classical offline work.

For every widened threshold `t`, the rank is `bisect_left(keys,t)` for
`0 <= t <= 2**w`. The sentinel `2**w` returns N. The existing extension above
that sentinel returns zero. Point output is the arbitrary-target XOR of
`found | first_position<<1 | payload<<(1+q)`; missing keys XOR zero.
The query is preserved and all private wires are restored to zero.

Inclusive range computes lower_bound(a) and lower_bound(b+1) with a widened
successor. Reversed and empty intervals set the empty flag. Nonempty output is
a uniform superposition of record positions and their original keys/payloads.
Range output requires zero initialization. Exact boundary ranks are distinct
from the certified full-state approximation error of range preparation.
Phases, coherent empty branches and external reference entanglement are part
of the contract. Measurement, postselection and query-dependent CPU dispatch
are prohibited.

An internal node owns the inclusive integer interval induced by ancestor
separator ranks. Duplicate separators can make an interval empty. Such paths
are unreachable on public inputs. Early leaves take zero digits until the
shared terminal frontier. Invalid catalog rows return zero and clean their
scratch. Other inactive states have a total reversible extension, not an
assertion of equality to a promised rank function. Every stage copies its
answer then reverses every preparation operation. Public query correctness
on all basis inputs therefore extends by linearity to entangled inputs.

Ownership and query tests live in `tests/test_final_kernel.py`. The unchanged
legacy collision regression remains in the existing resource-identity suite.
