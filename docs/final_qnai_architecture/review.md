# Skeptical self-review record

These are sequential self-review perspectives by the implementing agent, not
external peer reviews or independent human endorsements. Findings, corrections
and executable rechecks are recorded below; final evidence reconciliation is
added after the bounded campaign.

## Pass 1: quantum correctness and reversible mathematics

Checked the actual public interfaces before changing the kernel. Point returns
found/first-position/payload by arbitrary-output XOR. Range needs zero initial
outputs and returns positions, original keys and payloads; a widened b+1 handles
the largest native endpoint. Both guard predicates use the native low word but
constant-rank copies additionally test the widened high bit. All-equal and empty
ordinary domains remain defined. Early leaves and invalid prefixes were checked.

Ownership proof uses b as a possible rank and an exclusive key-search endpoint;
it does not remove rank b. Binary invariant and extra candidate-index bit were
checked by exhaustive intervals. Learned clamping is monotone even off-domain.
Signed error width bounds every prediction-plus-error pattern. Normalized
multiplication bounds every modular input pattern, not just active samples.
True compute/copy/uncompute clears helpers regardless of active mask. The final
copy promise is restricted to valid active paths; no arbitrary-internal-oracle
identity is asserted.

Two new-test fixture defects were found and fixed: an external reference used
`alloc` and aliased a free scratch wire; it now uses `alloc_fresh`. A test expected
model fitting on a width-one ownership domain, but the new policy deliberately
uses exact pivots there; the coherent model fixture now has a nontrivial domain.
Assertions were not relaxed to hide circuit errors. Tests compare full complex
range states, native point phases, mixed modes/precisions, high-bit native keys,
invalid padded prefixes, arbitrary point targets and all private scratch.
Expanded/symbolic gate ordering, histograms and depth agree on tractable circuits.
The unchanged legacy irregular-prefix collision regression runs in the full suite.

## Pass 2: database contribution and exact comparator strength

Prior winners used tiny learned leaves. Searching [0,m] at every exact leaf
included unreachable ranks and overstated the comparative value of learning.
The new baseline derives full-domain owned endpoints, implements coherent extreme
guards, constants and pivots, and retains generic binary when cheaper. A real
same-topology eight-record check shows the guard/pivot saves gates but increases
qubits. Both dimensions are reported; the result is not called joint dominance.

Classical affine rank prediction and correction are established by PGM-index.
Explicit QROM and qubit/gate trade-offs have established primary references.
Quantum B+ Tree uses a different memory and hybrid query contract and was not
reproduced as an identical native-circuit baseline. No field-first learned index,
quantum-trained model, universal advantage or conference-ready result is claimed.
The candidate contribution is joint coherent compilation, certification and
resource-aware choice. A deeper exact tree can legitimately win under explicit
QROM; shallowness and learned-node count are not objectives.

## Pass 3: experimental fairness and construction practicality

The new protocol charges the same exact parent to both post-parent arms, with
matched eight-evaluation budgets and shared caps. A parent reuse is not charged
as another post-parent evaluation. Research shares parent execution, while each
end-to-end arm charges its construction once. Diagnostic A1/Flat/absolute/removal
results do not donate free winners. Caps derive from fresh wide E+ and trigger
new searches, not retrospective filtering. Old source data and evidence remain
immutable and are labeled historical.

A preliminary run exposed a material coverage defect before a final conclusion:
E0 chose a deep tree of exact pivots, so fitting its unchanged topology proposed
no nontrivial models. The mixed arm did not fit structural alternatives before
selecting exact full evaluations. The run was stopped and losslessly archived.
The final policy now proposes learned terminal cohorts jointly with a bounded
number of structural edits. A regression test requires such proposals and keeps
the exact parent eligible. This is a general coverage repair, not a learned-win
rule. The preliminary 155.5296 seconds remain charged against the original
5,400-second allowance. The revised campaign has at most 5,244 seconds.

Fragment caches and audit retention are bounded, full calls consume slots, and
resume verifies immutable context and exact count parity. Worker RSS is sampled
for the guard and also reported as process high-water after serialization; neither
is a whole-system or physical-qubit claim. Host timing is isolated per worker,
not a gate-count-to-throughput conversion. Missing/failed arms cannot yield a
ratio. Full-state quantum tests are small; larger real cases are certified and
symbolically counted, not statevector executed.

The post-campaign validation adds explicit wide learned error-workspace tests,
where extra global prediction bits must be zero before a narrower signed copy,
and early-leaf promotion tests with mixed exact/learned terminal rows. Range and
native-phase witnesses use nonzero, distinct payloads, including duplicate keys
with different payloads. These additions address uncovered composition boundaries;
application code and the measured campaign source are unchanged.

Cleanup wording was also tightened: integer routing/rank/memory work is exact,
while inherited retained range-preparation controls are included in the full-state
epsilon guarantee. The delegated legacy classical path helper is not advertised
as the physical trace of guarded extreme branches.

## Final consistency and evidence replay

The final full suite passed 517 tests and eight subtests, with zero failures,
errors or skips. The focused kernel/search suite passed 79 tests. Application
source still matches measured commit `b092807`; the later changes add tests,
evidence tools and documentation. The 76 historical evidence files match their
starting hashes byte-for-byte.

A separate exported-evidence replay reconstructed 557 frozen snapshots without
refitting, verified 1,320 physical stage records, and checked complete native
histograms, allocations, caps, trace hashes and shared-parent budget accounting.
Of 1,983 analyzed candidate predictions, 1,128 have independent complete-count
checks and zero observed false supported bounds. The other 855 remain explicitly
unevaluated. Supplementary model-removal and equivalent-coordinate counts remain
separate from primary search budgets.

The report, tables and graph data agree: all completed primary mixed winners
retain an exact layout. Both resource ratios are one throughout the matched
fixed-fanout curve through 32K. The incomplete 64K group has no ratio. The
equivalent-coordinate diagnostic preserves frozen predictions, while showing
that lower gate use need not imply lower qubit use. No hardware throughput,
larger-size crossover or universal learned-index advantage follows.

Final guarded campaign time was 4,359.57 seconds plus 155.53 preliminary seconds,
or 75.25 minutes cumulatively. The unsuccessful preliminary coverage policy and
interrupted 64K attempt remain archived and charged. Evidence packaging was
accelerated by rebuilding identical exact topologies once per bounded cache,
without changing coefficients, source, counts or replay checks. The small
analyst-side timing overlap is disclosed in `evidence/host_scope_notes.json`.

The freeze verdict is exact-first with optional certified learning under an
explicit budget. This concludes the bounded architecture cycle. It is a
validated research implementation within its documented compiler/query scope,
with insufficient evidence for broad learned superiority or publication readiness.
