# Real-data pilot results

All six primary matched groups completed. The frozen experimental implementation is cfcfe9fca99d8b579f3aac135063a67a04720f65, descended from reviewed base bfadd9772b3b33bcfec7fd4a24ad0d05f9ea527e. Later additions package evidence and tests without changing the experimental implementation. The [manifest](evidence/pilot/provenance.json) binds exact sources, installed compiler dependencies, settings, checksums, worker outcomes, and original case-artifact hashes.

## Matched settings

The pilot uses verified official SOSD Books uint32 and Facebook uint64 files, unmodified native keys, original source-position uint32 payloads, identical nested source-ordinal samples, sample/query seeds 42/43, and 64 point plus 64 inclusive range workload checks. The baseline leaf capacity is 16. Predictor precision is automatic, requested minimum zero. All arms use direct QROM, raw full-width keys, binary correction, path traversal, compact phase-correct range preparation, epsilon 1e-10, and the same frozen native compiler.

Each search arm has allowance for 16 complete candidate evaluations including fallback, 128 proposals, 1,000,000 model-fit budget units, and one refinement step. Provable and adaptive-separator additionally have 128 bound analyses and lookahead eight. The feasibility limits are 100,000 peak logical qubits and no native-gate cap. Guards are 240 seconds and 4 GiB RSS per worker, within a 1,800-second study budget. The complete study, including source verification and preflight, took 717.83 seconds. No worker timed out or exceeded the RSS guard.

The balanced separator is one evaluated baseline. Diverse and provable each completed all 16 evaluation slots in every primary case. The adaptive-separator control completed 15 at 1K because its finite search exhausted unique candidates, and 16 elsewhere. No repeated candidate was added to make budgets appear equal. All eight packaged-real-data arm preflights and native/coherent preflight passed. Their results are retained separately and excluded from primary performance comparisons.

The generated 64-query workloads validate the classical reference behavior. The gate objective is the compiled cost of one point plus one range call, not 128 executed hardware queries. Small native/coherent witnesses test the circuit semantics. Large resource circuits are symbolically counted, not executed as full statevectors.

## Complete selected resources

Each cell is **combined native gates / peak logical qubits**. Peak is the maximum across the two separate operation circuits, not their sum. A is balanced separator, B is reviewed diverse semantics, C is provable, and D is adaptive separator-only.

| Dataset | Records | Fanout | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Books | 1K | 16 | 9,386,216 / 352 | 9,386,216 / 352 | 8,302,706 / 354 | 8,302,706 / 354 |
| Facebook | 1K | 16 | 10,426,127 / 544 | 10,426,127 / 544 | 9,279,713 / 546 | 9,279,713 / 546 |
| Books | 4K | 16 | 43,334,487 / 372 | 31,517,199 / 534 | 31,580,427 / 376 | 31,580,427 / 376 |
| Facebook | 4K | 16 | 46,010,160 / 564 | 43,945,548 / 790 | 33,684,948 / 568 | 33,684,948 / 568 |
| Books | 4K | 128 | 52,853,751 / 380 | 40,545,831 / 531 | 37,411,725 / 374 | 33,718,035 / 376 |
| Facebook | 4K | 128 | 55,817,520 / 572 | 44,848,704 / 787 | 35,917,836 / 568 | 35,917,836 / 568 |

Ratios use C divided by the named comparator. A value below one means lower consumption.

| Dataset | Records | Fanout | Gates C/A | Qubits C/A | Gates C/B | Qubits C/B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Books | 1K | 16 | 0.8846 | 1.0057 | 0.8846 | 1.0057 |
| Facebook | 1K | 16 | 0.8900 | 1.0037 | 0.8900 | 1.0037 |
| Books | 4K | 16 | 0.7288 | 1.0108 | 1.0020 | 0.7041 |
| Facebook | 4K | 16 | 0.7321 | 1.0071 | 0.7665 | 0.7190 |
| Books | 4K | 128 | 0.7078 | 0.9842 | 0.9227 | 0.7043 |
| Facebook | 4K | 128 | 0.6435 | 0.9930 | 0.8009 | 0.7217 |

C improves gates over B in five groups. In Books 4K/fanout 16 it uses 0.20% more gates and 29.59% fewer peak qubits. At fanout 128, C reduces both metrics relative to A and B in these tested cases. This is a finite matched pilot, not a scaling trend or a universal guarantee.

## What caused the improvements

Every selected C and D layout has **zero learned nodes**. B selects zero at 1K, 255 at 4K/fanout 16, and 127 at 4K/fanout 128. C and D select height three at 1K and 4K/fanout 16, versus balanced height two. At fanout 128 they select height two. Lower gate counts therefore do not require a shallower tree. Shorter shared correction schedules and changed explicit memory tables can outweigh an added level.

C and D select identical gate/qubit outcomes in five cases. In Books 4K/fanout 128, D uses fewer gates than C, while C uses two fewer peak qubits. Consequently the pilot demonstrates resource-aware separator-tree optimization, not a learned-predictor advantage or consistent superiority over an adaptive separator search.

Fixed-topology model-removal controls are available for B's four learned selections. Their combined native gates are 44,852,187 (Books/fanout 16), 54,569,967 (Books/fanout 128), 47,739,924 (Facebook/fanout 16), and 57,865,296 (Facebook/fanout 128). B's predictors save gates relative to those same topologies. This does not show that those topologies beat an independently adapted separator tree. C has no selected models to remove.

At A's peak-qubit cap, post-hoc filtering of the evaluated catalogs removes C's gate gains in the four fanout-16 groups. At 4K/fanout 128, C remains feasible and improves both resources relative to A. This filter is not a new cap-optimized construction run. Pareto-selected arms and exact cap-filtered costs are in [comparison details](evidence/pilot/comparison_details.json).

## Certificate coverage and overhead

The primary pilot recorded 1,338 proposals, including 992 duplicates, 292 complete evaluations across all arms, and 54 certified candidates that were not fully evaluated. All proposal outcomes and reasons are retained. C and D performed 244 pre-evaluation analyses. All 244 had finite exact gate bounds under the supported kernel. Of these, 190 were checked by full evaluation and all matched exactly, giving zero checked interval width and **zero false certifications**. The export audit also matches logical instruction counts, combined T/T-dagger counts, native operation histograms, and public-qubit lower bounds against full checkpoints.

There were 108 strictly positive parent-relative certificates, of which 88 were fully evaluated and confirmed. There were 124 non-improvement certificates and 12 undecided initial-reference cases. Empirical checking covers evaluated candidates. The unevaluated bounds rely on the compositional proof, not on an unperformed full count. Parent-relative improvement does not imply an improvement over the current incumbent or balanced separator.

| Dataset | Records | Fanout | C proposals | C fit units | C analyses / full evaluations | Analysis seconds | Selection seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Books | 1K | 16 | 61 | 1,444 | 23 / 16 | 6.03 | 14.74 |
| Facebook | 1K | 16 | 65 | 925 | 23 / 16 | 8.35 | 18.37 |
| Books | 4K | 16 | 54 | 1,448 | 23 / 16 | 6.41 | 17.49 |
| Facebook | 4K | 16 | 54 | 1,483 | 23 / 16 | 9.55 | 23.87 |
| Books | 4K | 128 | 53 | 5,603 | 23 / 16 | 7.05 | 26.01 |
| Facebook | 4K | 128 | 92 | 17,075 | 23 / 16 | 9.90 | 57.78 |

These host timings are exploratory. Profile reuse is identity-checked but arm order shares a cache. Some full profiles therefore exist from an earlier arm before C analyzes the corresponding layout. The predictor does not read those profiles. Pre-evaluation describes the order within the policy, with independent fresh-count parity tested separately. In particular, C is slower than B in Facebook 4K/fanout 128 (57.78 versus 40.92 seconds). There is no controlled construction-speed claim. The bound avoids full candidate query emission but still incurs fitting, catalog, integer-stage and shell analysis.

Peak-qubit upper bounds, depth, T-depth, hardware throughput, and physical qubits are unknown. Exact per-operation native/logical/T counts, peak logical qubits, range-state error bounds, and disjoint components are in [operation metrics](evidence/pilot/operation_metrics.json). Snapshot serialization size is recorded. Classical catalog-union bytes are unknown rather than inferred from one circuit.

## Reproduction and evidence

Use the [commands](README.md) with the same locked environment. The committed provenance records the actual run directory runs/provable_resource_pilot_v2. Full local samples and circuit checkpoints are excluded. The compressed evidence contains all proposal records, stage ledgers and case details, with lossless identifier references documented in the README. The [worked certificate](evidence/pilot/worked_certificate.json) demonstrates a profitable refinement before full evaluation, including a new terminal stage and explicit direct-QROM decoder statistics.

The supported full suite, focused tests, reviewed-policy parity regression, initial stopped source-identity attempt, and final self-review are linked from the README. No historical 100K count is relabeled as a new prediction or pilot observation.
