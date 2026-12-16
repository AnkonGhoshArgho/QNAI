# Automatic slope precision

QNAI 0.2.1 fixes loss of positive fitted slopes when native-width keys are used
with a small fixed number of fractional bits. The default construction policy is
now `auto` in the direct builder, configuration object, adaptive builder, planner,
command-line build and real-data benchmark. `fixed` retains explicit historical
precision for controlled comparisons and old snapshots.

## Cause

The predictor is

\[
p(t)=\min(m,\max(0,\lfloor(At+B)/2^f\rfloor)).
\]

The classical fit computes exact rational coefficients \(a,b\), then rounds
\(a2^f\) and \(b2^f\) to integers using ties-to-even. For original keys spread
across a large integer domain, \(a\) can be much smaller than one. At zero or a
few fractional bits its integer representation can be zero even though the fitted
slope is positive. The original smoke benchmark evaluated that low-precision seed
first. Exact correction protected answers but did not provide useful learned routing.

## Repair and bound

Let \([L,U]\) be the node's nonnegative owned query interval. Automatic precision
treats a requested precision as a lower bound. It chooses

\[
f\geq\operatorname{bitlength}(U)+1.
\]

Because each rounded coefficient differs from its exact coefficient by at most
\(2^{-(f+1)}\), the unrounded linear score satisfies

\[
\left|\frac{At+B}{2^f}-(at+b)\right|
\leq \frac{t+1}{2^{f+1}}
\leq \frac{U+1}{2^{f+1}}
\leq\frac14
\quad(L\leq t\leq U).
\]

This bound concerns coefficient quantization of the linear score. It is not a
bound on regression error, final state error, or an assertion that flooring
preserves every predicted integer. Exact error certificates are recomputed for
the actual integer predictor.

An additional exact check increases precision if a positive rational slope would
still round to zero. The implementation uses integer and rational arithmetic.
It preserves the rounding rule and retains truly constant fits. It never changes
a zero coefficient to one merely to make a model appear nonconstant.

The selected fractional width is saved in every node's frozen model. Snapshot
loading checks its declared policy, precision and exact-access certificate.
Historical snapshots without a policy field retain fixed-precision semantics.
All choices happen before circuit generation. The query circuit still evaluates
the same reversible integer expression without query-dependent classical work.

## Diagnostics and current evidence

`predictor_diagnostics` and saved candidate results distinguish positive fitted
slopes, nonzero integer slopes, genuine constant fits, slope underflow, prediction
variation and certified correction windows. A nonzero slope alone does not prove
that a discrete prediction varies or saves resources.

The four unchanged released Books/Facebook samples contain twenty positive fitted
slopes across their balanced reference snapshots. All twenty underflow at the old
zero-bit setting. Automatic precision retains all twenty and reports zero slope
underflows. Fourteen predictors vary over their owned domains. The other six
still have constant integer outputs after floor/clamp and require exact correction.
No useful-node count is inferred merely from a positive coefficient.

Regenerate the audit with a new output path:

```sh
.venv/bin/python scripts/check_precision.py --output runs/precision_audit/audit.json
```

The audit preserves keys, payloads, topology and query semantics. It checks exact
ranks against an independent sorted-array reference, verifies quantization bounds,
and saves corrected frozen models. Current circuit and certificate checks are in
`results/precision_fix/` and `reviews/precision_fix/`.

A corrected eight-record Books point candidate exceeded the existing one-million
logical-gate emission cap. Its nonzero coefficients and rejection are saved in
`results/precision_fix/books8_point_probe/`. This is a resource limit, not another
slope failure. No complete gate count is assigned to the rejected circuit. The
shared variable-coefficient arithmetic is a separate optimization problem.

## Historical results

The original smoke results remain unchanged under `results/real_release/`. They
used the underflowing fixed-precision seed and must not be treated as a tuned
learned-model evaluation. Their source is preserved in
`qnai/archives/v0.2.0/source.zip`, checked against its manifest and original commit.
Historical replay uses that source explicitly:

```sh
.venv/bin/python scripts/replay_candidate.py --source-version v0.2.0 \
  --candidate results/real_release/books_200M_uint32_8/separator_direct/candidate_0000
```

New runs default to automatic precision. To intentionally reproduce a fixed-width
quantization comparison, pass `--precision-policy fixed` with `--precisions`.
