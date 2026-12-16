# Precision-fix review

This is the implementer's targeted review, not a new independent three-reviewer
claim. Earlier cross-reviews remain attached to the original release.

The defect was coefficient underflow during quantization. The exact rational
least-squares slope was positive, while its low-precision integer representation
was zero. The repair selects precision before coefficient rounding and certificate
construction. It does not replace a rounded zero by one or alter input keys.

The owned-domain error argument is in docs/precision_policy.md. Increasing f until
a positive rational slope rounds nonzero terminates because the slope is a fixed
positive rational number. Ties-to-even remains unchanged. All-threshold error
certificates are recomputed for the final floor-and-clamp predictor. Genuine
constant and unreachable-domain fits may correctly retain A=0.

The default policy is propagated through direct building, BuilderConfig,
AdaptivePolicy, candidate generation, CandidateSpec, complete-cost evaluation,
local refinement, CLI build and CLI benchmarks. Thus a small candidate budget
cannot silently select the old underflowing zero-bit seed under automatic mode.
Explicit fixed mode remains available. Actual f and coefficient/error diagnostics
are persisted in the snapshot and candidate results.

Legacy snapshot configurations without the new field load as fixed precision.
Automatic snapshots validate their resolved width and reject reintroduced
positive-slope underflow. Historical source and evidence are checked separately
from current evidence. Historical replay restores the original source archive.

Two existing tests that intentionally require exact low fractional widths now
request fixed policy explicitly. Their original mathematical and snapshot checks
remain. Separate regressions test automatic widths and zero-slope rejection.

The complete suite passed 207 tests and eight subtests without failures or skips.
Tests include unchanged Books/Facebook data, 128-bit boundaries, exact rational
quantization-error comparisons, the halfway rounding case, legitimate constant
fits, arbitrary point targets, inverse execution, frozen snapshots, native
coherent queries, and inclusive range preparation.

The real-data audit reports twenty underflows before repair and zero afterward.
All twenty positive fits retain nonzero slopes. Fourteen discrete predictors vary.
Six small-node outputs remain constant after floor/clamp, which is distinct from
coefficient underflow. No resource improvement follows merely from positive A.
The corrected Books point candidate reached its existing logical gate cap, and
its incomplete total is not reported as a complete resource count.

The current integrated range witness was regenerated with current source hashes.
Its full-state and native interval bounds pass the requested tolerance. A normal
0.2.1 wheel installs outside the source tree with all phase plans and historical
replay assets, and preserves a positive slope on native 64-bit keys.
