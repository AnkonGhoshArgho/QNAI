# Final bounded results

These are fresh final-backend logical resource counts on checksum-verified SOSD subsets. Application source is b092807, with the full source/runtime identity in `evidence/campaign_execution.json`. Legacy pilot tables are historical and are not pooled here. The objective J counts one complete point plus one complete inclusive range circuit. Q is the larger circuit width, not physical error-corrected qubits.

## Primary 4K/F128 comparisons

Each E+/L+ arm charges its common exact parent (at most 16 full evaluations) plus at most eight additional full evaluations. All phases retain exact fallback. Wide cap is 100,000 logical wires. Strict and relaxed caps are rebuilt from fresh wide E+ Q_ref, using floor multipliers 1, 1.25 and 1.10.

| Dataset | Cap mode | Cap | E+ J | E+ Q | L+ J | L+ Q | Selected learned nodes | J ratio L+/E+ | Q ratio L+/E+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books | plus10 | 361 | 13,358,109 | 329 | 13,358,109 | 329 | 0 | 1.0000 | 1.0000 |
| Books | plus25 | 411 | 13,358,109 | 329 | 13,358,109 | 329 | 0 | 1.0000 | 1.0000 |
| Books | strict | 329 | 13,358,109 | 329 | 13,358,109 | 329 | 0 | 1.0000 | 1.0000 |
| Books | wide | 100000 | 13,358,109 | 329 | 13,358,109 | 329 | 0 | 1.0000 | 1.0000 |
| Facebook | plus10 | 573 | 14,519,046 | 521 | 14,519,046 | 521 | 0 | 1.0000 | 1.0000 |
| Facebook | plus25 | 651 | 14,519,046 | 521 | 14,519,046 | 521 | 0 | 1.0000 | 1.0000 |
| Facebook | strict | 521 | 14,519,046 | 521 | 14,519,046 | 521 | 0 | 1.0000 | 1.0000 |
| Facebook | wide | 100000 | 14,519,046 | 521 | 14,519,046 | 521 | 0 | 1.0000 | 1.0000 |

A ratio of one with zero selected learned nodes means the mixed policy retained an exact configuration. It is not evidence that a learned circuit has identical cost. No hardware throughput is inferred.

## Per-operation accounting at 4K wide

| Dataset | Arm | Operation | Native gates | Logical gates | T | T-adjoint | T total | Circuit width | Peak live |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books | E+ | point | 4,640,907 | 1,313,051 | 950816 | 713112 | 1663928 | 198 | 198 |
| Books | E+ | range | 8,717,202 | 2,269,572 | 1837676 | 1382205 | 3219881 | 329 | 327 |
| Books | L+ | point | 4,640,907 | 1,313,051 | 950816 | 713112 | 1663928 | 198 | 198 |
| Books | L+ | range | 8,717,202 | 2,269,572 | 1837676 | 1382205 | 3219881 | 329 | 327 |
| Facebook | E+ | point | 5,010,953 | 1,498,521 | 1003552 | 752664 | 1756216 | 294 | 294 |
| Facebook | E+ | range | 9,508,093 | 2,603,503 | 1968236 | 1480125 | 3448361 | 521 | 519 |
| Facebook | L+ | point | 5,010,953 | 1,498,521 | 1003552 | 752664 | 1756216 | 294 | 294 |
| Facebook | L+ | range | 9,508,093 | 2,603,503 | 1968236 | 1480125 | 3448361 | 521 | 519 |

Counts use Pauli-X, Hadamard, phase and inverse phase, T and inverse T, and controlled-NOT gates. The exact seven-T Toffoli decomposition is unchanged. Stage integers have no synthesis error. Range-state approximation and native rotation synthesis share epsilon=1e-10; each evaluated circuit checks the sum of their certified bounds. Full per-operation histograms, error bounds, component ledgers and reference checks are in `evidence/pilot/case_details.jsonl.gz`. Depth and T-depth for these large resource circuits were not computed. Small expanded/native depth parity is tested separately.

## Learned diagnostics and normalization

| Dataset | Coordinates | Best evaluated learned J | Q | Models | Height | J / E+ | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Books | absolute | 16,763,235 | 482 | 1023 | 10 | 1.2549 | FEASIBLE |
| Books | local | 15,722,799 | 509 | 1023 | 10 | 1.1770 | FEASIBLE |
| Facebook | absolute | 20,719,608 | 741 | 1023 | 10 | 1.4271 | FEASIBLE |
| Facebook | local | 16,212,708 | 695 | 1023 | 10 | 1.1167 | FEASIBLE |

These are candidates evaluated inside L+, not selected winners or extra free search results. They can improve relative to another learned representation while still losing to exact. The local and absolute fitters may choose different coefficients/precision; that comparison includes fitting and coordinate effects and is not an isolated arithmetic-only causal experiment. The separate L-abs arm has an equal post-parent budget. A winning learned configuration would additionally require optimized same-topology model-removal attribution.

| Dataset | Fixed-topology exact J | Exact Q | Local learned J | Local Q |
| --- | --- | --- | --- | --- |
| Books | 21,255,267 | 339 | 15,722,799 | 509 |
| Facebook | 22,855,332 | 531 | 16,212,708 | 695 |

These exact counterfactuals were already independently fully evaluated within L+. They remove models under the same topology, guard and kernel; they are not an extra optimization over every exact kernel alternative. They show a local effect, while E+ remains the stronger independently tuned comparator.

| Dataset | Coordinates | Coordinate bits | Common f | A bits | Numerator bits | Error bits | Local rank bits | Descriptor bits | Rounds | Key-QROM gates | Descriptor gates | Other stage gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books | absolute | 32 | 29 | 18 | 51 | 4 | 3 | 99 | 1 | 1271020 | 218900 | 476008 |
| Books | local | 25 | 24 | 15 | 41 | 4 | 3 | 111 | 1 | 1271020 | 196788 | 324714 |
| Facebook | absolute | 64 | 36 | 19 | 84 | 4 | 3 | 133 | 1 | 1329496 | 275970 | 887540 |
| Facebook | local | 28 | 28 | 9 | 38 | 4 | 3 | 105 | 1 | 1329496 | 200196 | 212164 |

Terminal costs include the stage inverse. The shared width uses the actual maximum, including outliers. Descriptor/base overhead can outweigh width reductions. Full owned-span medians/p95/max and tiny-leaf reachable-prediction/error-span diagnostics are in diagnostics.json. These do not turn a tiny threshold-like predictor into a distinct distribution-learning contribution.

| Dataset | Supplementary diagnostic | J | Q | Models | Own full calls |
| --- | --- | --- | --- | --- | --- |
| Books | wide_equivalent_absolute | 16,209,471 | 473 | 1023 | 1 |
| Books | wide_fixed | 13,358,109 | 329 | 0 | 0 |
| Books | wide_regression | 13,358,109 | 329 | 0 | 8 |
| Books | wide_remove_best_local | 21,255,267 | 339 | 0 | 4 |
| Facebook | wide_equivalent_absolute | 17,824,128 | 711 | 1023 | 1 |
| Facebook | wide_fixed | 14,519,046 | 521 | 0 | 0 |
| Facebook | wide_regression | 14,519,046 | 521 | 0 | 8 |
| Facebook | wide_remove_best_local | 22,855,332 | 531 | 0 | 4 |

These post-selection checks are outside primary arm budgets and remain charged to the cumulative allowance. Regression uses the same exact parent and post-parent limits. Fixed-topology insertion performs no new full evaluation when only constant/pivot domains are eligible. Model removal independently selects among four exact guard/kernel alternatives on the best evaluated local topology. Equivalent absolute execution translates B to B-A*base and preserves every frozen prediction, fractional precision and error certificate. It isolates representation cost: normalization saves gates in these cases, while its qubit effect differs by dataset. Neither learned representation beats independently tuned E+.

## Controls and exact topology

| Dataset | Control | J | Q | Height | Learned nodes | Own full calls |
| --- | --- | --- | --- | --- | --- | --- |
| Books | A1 | 45,121,347 | 359 | 2 | 0 | 4 |
| Books | E+ | 13,358,109 | 329 | 11 | 0 | 8 |
| Books | E0 | 13,358,109 | 329 | 11 | 0 | 16 |
| Books | Flat | 95,706,111 | 380 | 0 | 0 | 4 |
| Books | L+ | 13,358,109 | 329 | 11 | 0 | 8 |
| Books | L-abs | 13,358,109 | 329 | 11 | 0 | 8 |
| Facebook | A1 | 47,708,196 | 551 | 2 | 0 | 4 |
| Facebook | E+ | 14,519,046 | 521 | 11 | 0 | 8 |
| Facebook | E0 | 14,519,046 | 521 | 11 | 0 | 16 |
| Facebook | Flat | 100,700,400 | 572 | 0 | 0 | 4 |
| Facebook | L+ | 14,519,046 | 521 | 11 | 0 | 8 |
| Facebook | L-abs | 14,519,046 | 521 | 11 | 0 | 8 |

A1 is balanced improved exact, E0/E+ tune exact layout, and Flat pays explicit full-table key and record access. Structural depth is not a cost proxy. Tiny-leaf audits and actual fanout/leaf distributions are in `evidence/pilot/diagnostics.json`. Width-zero/one domains use constants/pivots without counting them as learned. See `baseline_audit.md` for the controlled old/new same-topology test.

## Fixed-fanout scaling and crossover

| Dataset | Records | Cap policy | J ratio L+/E+ | Q ratio L+/E+ | Finite-group outcome |
| --- | --- | --- | --- | --- | --- |
| Books | 1000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 1000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 2000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 2000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 4000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 4000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 8000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 8000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 16000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 16000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 32000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Books | 32000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 1000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 1000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 2000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 2000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 4000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 4000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 8000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 8000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 16000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 16000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 32000 | strict | 1.0000 | 1.0000 | EXACT PREFERRED |
| Facebook | 32000 | wide | 1.0000 | 1.0000 | EXACT PREFERRED |

Only completed matched fixed-F128 groups appear. The 1K/F16 sanity runs are not size-only neighbors of F128 results. A strict learned crossover needs a certified nonconstant selected model and a gate win at two consecutive doubled sizes; a three-size declining ratio is only a trend. No interpolation or large-scale benefit is established by a missing group. See the predeclared rule in `study_plan.md`.

## Host costs, validation and incomplete evidence

| Dataset | Arm | Worker body seconds | Charged process seconds | Own RSS MiB | Own full calls | Parent full calls charged | Fit trials |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Books | E+ | 21.55 | 56.09 | 237.6 | 8 | 16 | 0 |
| Books | E0 | 33.01 | 33.80 | 239.6 | 16 | 0 | 0 |
| Books | L+ | 30.37 | 65.04 | 241.3 | 8 | 16 | 77476 |
| Facebook | E+ | 24.84 | 70.28 | 293.7 | 8 | 16 | 0 |
| Facebook | E0 | 43.84 | 44.61 | 291.6 | 16 | 0 | 0 |
| Facebook | L+ | 32.16 | 77.67 | 313.1 | 8 | 16 | 77476 |

Workers are sequential isolated processes. Their source/compiler caches start separately; OS cache coldness is not asserted. Parent time is added to each post-parent arm for end-to-end construction. The charged process column sums externally guarded launch-to-exit times for the isolated parent/post-parent phases, including process imports and final serialization; it is not a measured monolithic process. Worker body time excludes startup. RSS is process high-water after serialization; the watchdog separately samples its guard. These host costs include offline circuit construction/counting, not hardware query execution. Fitting, trial/pair counts, bound/fragment work, full emission and writing timers are recorded; catalog/source/materialization subtimers not individually measured are not invented.

The final study persisted 845,529,893 host-artifact bytes. The lossless export occupies 130,362,737 bytes including frozen layouts, catalogs and full allocation traces. These sizes exclude shared input files and the interpreter. The exact inventory and exclusions are in `evidence/storage_scope.json`.

The export contains 1,983 analyzed candidate predictions, 1,128 independently full-count checked predictions, 855 not fully evaluated predictions and zero observed false supported bounds. The unevaluated group is not described as empirically checked. Counts include partial-worker audits when present.

Guarded final-campaign attempts total 4359.57 seconds. The separate preliminary campaign consumed 155.53 seconds and remains charged against the cumulative allowance. Attempt/status records include incomplete/timeout outcomes. No missing arm is assigned a result.

| Case | Status | Reason scope |
| --- | --- | --- |
| cases/books/64000_128/wide/E+ | INTERRUPTED | No completed matched result |

![4K logical resources](figures/resources_4k.svg)

4K wide resources. Diagnostic local candidates are not selected winners.

![Wide-cap fixed-fanout ratios](figures/ratios_wide.svg)

Completed fixed-F128 wide groups. Lines connect sampled sizes.

![Evaluated local-model overhead](figures/learned_candidates.svg)

Best fully evaluated feasible local-model candidates within L+, divided by E+. These are diagnostics, not selected winners.

![Strict-cap fixed-fanout ratios](figures/ratios_strict.svg)

Fresh exact-reference cap policy at each completed size.

All values are traceable to `evidence/pilot/summary.json`, `case_details.jsonl.gz`, `candidate_audit.jsonl.gz`, `stage_ledgers.jsonl.gz`, `snapshots.jsonl.gz`, `attempts.jsonl.gz` and their source/artifact hashes in provenance.json. The exporter independently rejects gate, histogram, allocation and component-sum mismatches.
