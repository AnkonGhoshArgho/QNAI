# Fresh real-data results

These results test incremental learned benefit over a tuned exact index. They are deterministic logical circuit resources and host construction measurements. They do not measure quantum hardware latency or throughput. Only completed matched primary groups support comparisons below.

The campaign used source head `d22ac1731ddc4b98e8eb36cecba2359fce7a7a33`, ended `COMPLETE_WITH_INCOMPLETE_CASES`, and consumed 1913.14 seconds of cumulative wall allowance. Source hashes, verified original SOSD identities, workload fingerprints, settings and output hashes are in [provenance.json](evidence/pilot/provenance.json). The P0-only historical recheck consumed 717.05 seconds separately.

Native Books uint32 and Facebook uint64 keys are unchanged. Payloads are original uint32 source ordinals. Samples are nested with seed 42. Reference workloads use seed 43 and 64 point plus 64 inclusive range queries. Leaf capacity is 16 and epsilon is 1e-10. All arms use direct/raw/binary/path/shared/compact semantics. The objective is one point circuit plus one range circuit, with both inverses included. A workload peak is the maximum of the two circuit widths.

## Completion and budgets

| Dataset | Records | Fanout | Outcome | Missing primary arms |
| --- | --- | --- | --- | --- |
| books | 1,000 | 16 | COMPLETE | none |
| facebook | 1,000 | 16 | COMPLETE | none |
| books | 4,000 | 128 | COMPLETE | none |
| facebook | 4,000 | 128 | COMPLETE | none |
| books | 10,000 | 128 | NOT_COMPLETED | separator, diverse, provable, adaptive-exact, insertion, exact-post-parent, certified-learned |
| facebook | 10,000 | 128 | NOT_COMPLETED | separator, diverse, provable, adaptive-exact, insertion, exact-post-parent, certified-learned |
| books | 100,000 | 128 | NOT_COMPLETED | separator, diverse, provable, adaptive-exact, insertion, exact-post-parent, certified-learned |
| facebook | 100,000 | 128 | NOT_COMPLETED | separator, diverse, provable, adaptive-exact, insertion, exact-post-parent, certified-learned |

B, C, D and F each have 16 complete-evaluation slots, including initial construction. D and F share the separator allocation and three-generation schedule. The fixed-topology E and exact control X each receive eight additional slots including their parent, after D has been built. Thus E/X are attribution diagnostics with 16+8 charged evaluations, not sixteen-slot end-to-end competitors. Actual consumption appears below. Proposal, bound and fit limits are finite and shared across each arm's phases.

Partial workers and their complete generated/rejected candidate audits are archived separately in `incomplete_case_audit.jsonl.gz`. They never provide a selected winner. Deferred small fanout alternatives and larger fanout-16 groups were declared before observing outcomes. Larger configurations without a completed group do not establish a crossover or a resource failure.

## Complete primary groups

### Books 1,000/F16

| Arm | Combined gates | Peak logical qubits | Models | Height | Full evaluations | Final attempt construction s | RSS MiB | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A balanced | 9,386,216 | 352 | 0 | 2 | 1 | 4.73 | 137.8 | True |
| B diverse | 9,386,216 | 352 | 0 | 2 | 16 | 23.49 | 171.7 | True |
| C corrected one-step | 8,302,706 | 354 | 0 | 3 | 16 | 35.73 | 308.9 | True |
| D tuned exact | 7,210,652 | 356 | 0 | 5 | 16 | 22.93 | 206.8 | True |
| E insertion | 7,210,652 | 356 | 0 | 5 | 8 | 20.03 | 256.1 | True |
| X exact post-parent | 7,210,652 | 356 | 0 | 5 | 8 | 13.74 | 180.9 | True |
| F new mixed | 8,182,742 | 490 | 488 | 3 | 16 | 31.45 | 239.1 | True |

### Books 4,000/F128

| Arm | Combined gates | Peak logical qubits | Models | Height | Full evaluations | Final attempt construction s | RSS MiB | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A balanced | 52,853,751 | 380 | 0 | 2 | 1 | 5.08 | 157.8 | True |
| B diverse | 40,545,831 | 531 | 127 | 2 | 16 | 30.63 | 217.0 | True |
| C corrected one-step | 37,411,725 | 374 | 0 | 2 | 16 | 52.35 | 700.0 | True |
| D tuned exact | 26,580,723 | 380 | 0 | 5 | 16 | 33.68 | 345.1 | True |
| E insertion | 26,580,723 | 380 | 0 | 5 | 8 | 38.26 | 520.1 | True |
| X exact post-parent | 26,580,723 | 380 | 0 | 5 | 8 | 22.34 | 296.8 | True |
| F new mixed | 21,779,883 | 542 | 1024 | 2 | 16 | 44.40 | 307.1 | True |

### Facebook 1,000/F16

| Arm | Combined gates | Peak logical qubits | Models | Height | Full evaluations | Final attempt construction s | RSS MiB | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A balanced | 10,426,127 | 544 | 0 | 2 | 1 | 5.16 | 165.2 | True |
| B diverse | 10,426,127 | 544 | 0 | 2 | 16 | 43.97 | 272.8 | True |
| C corrected one-step | 9,279,713 | 546 | 0 | 3 | 16 | 76.32 | 422.4 | True |
| D tuned exact | 8,098,523 | 548 | 0 | 5 | 16 | 31.60 | 224.0 | True |
| E insertion | 8,098,523 | 548 | 0 | 5 | 8 | 28.40 | 313.4 | True |
| X exact post-parent | 8,098,523 | 548 | 0 | 5 | 8 | 17.86 | 205.2 | True |
| F new mixed | 9,279,713 | 546 | 0 | 3 | 16 | 44.75 | 323.5 | True |

### Facebook 4,000/F128

| Arm | Combined gates | Peak logical qubits | Models | Height | Full evaluations | Final attempt construction s | RSS MiB | Cold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A balanced | 55,817,520 | 572 | 0 | 2 | 1 | 5.60 | 188.0 | True |
| B diverse | 44,848,704 | 787 | 127 | 2 | 16 | 45.50 | 323.8 | True |
| C corrected one-step | 35,917,836 | 568 | 0 | 2 | 16 | 82.28 | 694.8 | False |
| D tuned exact | 28,221,396 | 572 | 0 | 5 | 16 | 44.73 | 343.1 | True |
| E insertion | 28,221,396 | 572 | 0 | 5 | 8 | 49.31 | 522.7 | True |
| X exact post-parent | 28,221,396 | 572 | 0 | 5 | 8 | 27.72 | 297.3 | True |
| F new mixed | 25,559,820 | 795 | 1024 | 2 | 16 | 64.53 | 381.4 | True |

A retried worker's successful-attempt construction time excludes its interrupted attempt. The runtime/provenance retains all attempt times, and case details report their cumulative guarded wall time. Earlier-attempt RSS is unknown if the process was killed before writing it. Reported RSS is the worker's high-water observation immediately before final result serialization. A later serialization or process-exit peak is not captured. Interruption audits are preserved separately. Such a retry is not a cold construction measurement.

The ratios below are F/reference. Values below one use fewer resources. Gate and qubit ratios have separate denominators. E/X are excluded from equal end-to-end-budget claims.

| Case | F/D gates | F/D qubits | F/B gates | F/B qubits | F/C gates | F/C qubits | F/A gates | F/A qubits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | 1.1348 | 1.3764 | 0.8718 | 1.3920 | 0.9856 | 1.3842 | 0.8718 | 1.3920 |
| Books 4,000/F128 | 0.8194 | 1.4263 | 0.5372 | 1.0207 | 0.5822 | 1.4492 | 0.4121 | 1.4263 |
| Facebook 1,000/F16 | 1.1459 | 0.9964 | 0.8900 | 1.0037 | 1.0000 | 1.0000 | 0.8900 | 1.0037 |
| Facebook 4,000/F128 | 0.9057 | 1.3899 | 0.5699 | 1.0102 | 0.7116 | 1.3996 | 0.4579 | 1.3899 |

## Per-operation resources

All arms' complete per-operation histograms, logical gates, T/T-adjoint counts, component ledgers and error bounds are saved in `operation_metrics.jsonl.gz`. The central D/F comparison is shown here. T and T-adjoint are instruction counts, not T-depth.

| Case | Arm | Operation | Native gates | Logical gates | T | T-adjoint | Circuit qubits | Peak live |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | adaptive-exact | point | 2,388,665 | 638,665 | 500,000 | 375,000 | 227 | 227 |
| Books 1,000/F16 | adaptive-exact | range | 4,821,987 | 1,218,989 | 1,024,642 | 772,359 | 356 | 354 |
| Books 1,000/F16 | certified-learned | point | 2,712,695 | 666,595 | 584,600 | 438,450 | 362 | 362 |
| Books 1,000/F16 | certified-learned | range | 5,470,047 | 1,274,849 | 1,193,842 | 899,259 | 490 | 488 |
| Books 4,000/F128 | adaptive-exact | point | 9,048,445 | 2,470,209 | 1,879,496 | 1,409,622 | 245 | 245 |
| Books 4,000/F128 | adaptive-exact | range | 17,532,278 | 4,583,888 | 3,695,036 | 2,775,225 | 380 | 378 |
| Books 4,000/F128 | certified-learned | point | 7,448,165 | 2,078,353 | 1,534,232 | 1,150,674 | 409 | 409 |
| Books 4,000/F128 | certified-learned | range | 14,331,718 | 3,800,176 | 3,004,508 | 2,257,329 | 542 | 540 |
| Facebook 1,000/F16 | adaptive-exact | point | 2,656,579 | 743,507 | 546,592 | 409,944 | 323 | 323 |
| Facebook 1,000/F16 | adaptive-exact | range | 5,441,944 | 1,424,994 | 1,142,914 | 861,063 | 548 | 546 |
| Facebook 1,000/F16 | certified-learned | point | 3,050,309 | 911,193 | 611,176 | 458,382 | 322 | 322 |
| Facebook 1,000/F16 | certified-learned | range | 6,229,404 | 1,760,366 | 1,272,082 | 957,939 | 546 | 544 |
| Facebook 4,000/F128 | adaptive-exact | point | 9,578,403 | 2,808,423 | 1,934,280 | 1,450,710 | 341 | 341 |
| Facebook 4,000/F128 | adaptive-exact | range | 18,642,993 | 5,223,307 | 3,829,692 | 2,876,217 | 572 | 570 |
| Facebook 4,000/F128 | certified-learned | point | 8,691,211 | 2,524,183 | 1,762,008 | 1,321,506 | 566 | 566 |
| Facebook 4,000/F128 | certified-learned | range | 16,868,609 | 4,654,827 | 3,485,148 | 2,617,809 | 795 | 793 |

All exported selected range error bounds satisfy epsilon. Exact rank boundaries are independent of the approximate state-preparation bound. Depth, T-depth, physical qubits and hardware throughput are unavailable and are not inferred from gate totals.

## Learned attribution, including nonwinners

| Case | Arm | Best analyzed learned bound | Fully evaluated feasible learned gates | Its qubits | Learned models | Selected learned models |
| --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | insertion | {'lower': 7448684, 'upper': 7448684} | 7,448,684 | 459 | 1 | 0 |
| Books 1,000/F16 | certified-learned | {'lower': 8182742, 'upper': 8182742} | 8,182,742 | 490 | 488 | 488 |
| Books 4,000/F128 | insertion | {'lower': 26874603, 'upper': 26874603} | 26,874,603 | 489 | 1 | 0 |
| Books 4,000/F128 | certified-learned | {'lower': 21779883, 'upper': 21779883} | 21,779,883 | 542 | 1024 | 1024 |
| Facebook 1,000/F16 | insertion | {'lower': 8452823, 'upper': 8452823} | 8,452,823 | 715 | 1 | 0 |
| Facebook 1,000/F16 | certified-learned | {'lower': 10158725, 'upper': 10158725} | 10,158,725 | 743 | 488 | 0 |
| Facebook 4,000/F128 | insertion | {'lower': 28631544, 'upper': 28631544} | 28,631,544 | 745 | 1 | 0 |
| Facebook 4,000/F128 | certified-learned | {'lower': 25559820, 'upper': 25559820} | 25,559,820 | 795 | 1024 | 1024 |

The archive retains the best analyzed candidate's actual or unknown feasibility and exact interval even when it was not fully evaluated. An analyzed bound does not replace a selected, fully counted configuration. Attributions compare E to its identical D topology and to X's equally budgeted post-parent exact search.

## Fresh strict-cap construction

| Case | Cap | Arm | Combined gates | Peak logical qubits | Models | Full evaluations |
| --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | 352 | adaptive-exact | 8,218,760 | 352 | 0 | 16 |
| Books 1,000/F16 | 352 | certified-learned | 9,386,216 | 352 | 0 | 16 |
| Books 1,000/F16 | 352 | exact-post-parent | 8,218,760 | 352 | 0 | 8 |
| Books 1,000/F16 | 352 | gate-only | 9,386,216 | 352 | 0 | 16 |
| Books 1,000/F16 | 352 | insertion | 8,218,760 | 352 | 0 | 8 |
| Facebook 1,000/F16 | 544 | adaptive-exact | 9,200,159 | 544 | 0 | 16 |
| Facebook 1,000/F16 | 544 | certified-learned | 10,426,127 | 544 | 0 | 16 |
| Facebook 1,000/F16 | 544 | exact-post-parent | 9,200,159 | 544 | 0 | 8 |
| Facebook 1,000/F16 | 544 | gate-only | 10,426,127 | 544 | 0 | 16 |
| Facebook 1,000/F16 | 544 | insertion | 9,200,159 | 544 | 0 | 8 |

These are new cap-constrained searches at each balanced separator's actual circuit-qubit limit. They are not post-hoc filtering. The gate-only ablation disables cap-feasibility ordering during scheduling. It retains the final cap and the same gate/qubit/exact/learned parent categories. It is not an ablation of every qubit-aware beam rule. Infeasible learned candidates remain diagnostic records and cannot become final selections. Neither scheduling variant improves on D in these strict-cap cases.

## Matched-budget ablations

| Case | Arm | Combined gates | Peak logical qubits | Models | Full evaluations |
| --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | one-step | 8,302,706 | 354 | 0 | 16 |
| Books 1,000/F16 | regression | 8,302,706 | 354 | 0 | 16 |
| Books 1,000/F16 | certified-learned | 8,182,742 | 490 | 488 | 16 |
| Books 4,000/F128 | certified-learned | 21,779,883 | 542 | 1024 | 16 |
| Facebook 1,000/F16 | one-step | 9,279,713 | 546 | 0 | 16 |
| Facebook 1,000/F16 | regression | 9,279,713 | 546 | 0 | 16 |
| Facebook 1,000/F16 | certified-learned | 9,279,713 | 546 | 0 | 16 |
| Facebook 4,000/F128 | certified-learned | 25,559,820 | 795 | 1024 | 16 |

One-step versus three-step uses the same total evaluation limit. The regression arm uses the original automatic-precision fitter within the new search. The bucket arm searches exact quantized constraints and re-certifies each model. Generic worker metadata also carries a configured fitter for old arms that ignore that field. The exporter records `effective_fitter=regression` for B/C and `none` for exact-only arms. Normalized-coordinate execution remains unavailable, so no normalized result is claimed.

## Cold construction and estimator overhead

| Case | Arm | Repetition | Isolated cold cache | Construction s | Worker s | RSS MiB | Gates | Qubits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | adaptive-exact | 0 | True | 22.93 | 23.47 | 206.8 | 7,210,652 | 356 |
| Books 1,000/F16 | certified-learned | 0 | True | 31.45 | 32.82 | 239.1 | 8,182,742 | 490 |
| Books 1,000/F16 | adaptive-exact | 1 | True | 22.96 | 23.50 | 204.8 | 7,210,652 | 356 |
| Books 1,000/F16 | certified-learned | 1 | True | 31.59 | 32.21 | 238.9 | 8,182,742 | 490 |

The two representative repetitions used separate processes and profile caches. Gate/qubit determinism is checked across repetitions. They support reporting observed host costs, not statistical superiority or a hardware query rate. Other single-run times are descriptive. Resumed partial arms are marked noncold. Short policy/export correctness checks overlapped later nonrepresentative workers, not these two representative repetitions.

| Case | Arm | Fits | Proposals | Bound analyses | Full evaluations | Fit s | Analysis s | Full counting s | Audit s | Fragment hits/misses | Persisted MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | adaptive-exact | 0 | 117 | 22 | 16 | 0.00 | 8.08 | 13.46 | 0.59 | 33/43 | 16.25 |
| Books 1,000/F16 | certified-learned | 21903 | 53 | 22 | 16 | 1.67 | 8.10 | 20.23 | 0.50 | 33/32 | 12.26 |
| Books 4,000/F128 | adaptive-exact | 0 | 67 | 22 | 16 | 0.00 | 10.48 | 18.83 | 1.86 | 33/43 | 33.37 |
| Books 4,000/F128 | certified-learned | 82201 | 50 | 22 | 16 | 6.07 | 9.65 | 25.51 | 1.16 | 26/32 | 17.66 |
| Facebook 1,000/F16 | adaptive-exact | 0 | 117 | 22 | 16 | 0.00 | 9.24 | 20.92 | 0.59 | 33/43 | 16.27 |
| Facebook 1,000/F16 | certified-learned | 21007 | 60 | 25 | 16 | 1.78 | 11.80 | 29.60 | 0.53 | 39/35 | 12.69 |
| Facebook 4,000/F128 | adaptive-exact | 0 | 67 | 22 | 16 | 0.00 | 11.69 | 28.56 | 1.89 | 33/43 | 33.43 |
| Facebook 4,000/F128 | certified-learned | 84910 | 51 | 22 | 16 | 7.20 | 11.91 | 42.28 | 1.17 | 26/32 | 17.68 |

Analysis includes its shell, fragment, allocation and identity substeps. These timers overlap and must not be summed as disjoint phases. Decoder construction is included in fragment emission rather than separately timed. The archive also records source hashing, catalog planning, snapshot/cohort verification, cache eviction, serialized snapshot bytes and classical catalog union bytes. No complete candidate circuit is built for prediction. Changed fragments and full catalogs still require real classical work. There is no demonstrated construction-speed advantage.

## Certificate audit

| Scope | Analyzed | Checked full predictions | Not fully evaluated | Unknown | Exact qubit intervals checked | Positive parent certificates | Positive certificates checked | False bounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold_timing_replica | 44 | 32 | 12 | 0 | 32 | 14 | 10 | 0 |
| packaged_real_preflight | 50 | 36 | 14 | 0 | 36 | 11 | 7 | 0 |
| real_nested_pilot | 614 | 448 | 166 | 0 | 448 | 166 | 133 | 0 |

Each checked finite certificate has exact native/logical/T counts, native histograms, circuit logical width and peak live allocation. Every checked gate and qubit interval has zero width and contains the independent complete count. Unevaluated certificates are not empirical validations. Partial-worker validation totals are reported separately in coverage. Positive parent savings need not beat the final or independently tuned exact index.

The P0-only historical recheck freshly evaluated all 206 previously evaluated v1 pilot predictions with no mismatch. It does not empirically validate the 58 previously unevaluated predictions. The original identity is still unsound: the constructed irregular-tree counterexample demonstrates an 888-gate objective error. Historical pilot agreement cannot overturn that counterexample.

## Worked precision refinement and failure of depth-only reasoning

On Books 1K, refining an existing learned cohort leaves its final stage at one correction round, while reducing numerator width from 65 to 45 and coefficient width from 32 to 12. Prediction gates fall from 959,296 to 297,376. The stage sum falls by 660,386, producing exactly six times that saving, 3,962,316, in the combined objective. Peak circuit qubits fall from 550 to 490. The attempted smaller correction bucket is not fully achieved. This is a precision/arithmetic saving, not a removed shared probe round.

Nevertheless, the final learned layout has height 3, 488 models, 8,182,742 gates and 490 qubits. D has height 5, no models, 7,210,652 gates and 356 qubits. Shallower traversal does not compensate for complete reversible arithmetic and QROM costs.

At 4K, complete cohorts achieve an actual shared-round reduction. Books refits the 1,023 remaining blockers while retaining a model whose bound already meets the target. Facebook refits all 1,024 blockers. Both final terminal frontiers contain 1,024 learned leaves. The following costs describe one complete terminal stage, including its cleanup, before and after that intervention on the already mixed parent.

| Dataset | Rounds | Numerator width | Prediction gates | Key-QROM gates | Descriptor-QROM gates | Other correction/rank gates | Complete stage saving |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Books | 2 to 1 | 65 to 53 | 962,064 to 536,112 | 2,559,368 to 1,279,684 | 184,954 to 228,020 | 36,672 to 15,874 | 1,683,368 |
| Facebook | 2 to 1 | 102 to 84 | 1,875,444 to 876,768 | 2,676,320 to 1,338,160 | 190,626 to 284,956 | 54,228 to 24,702 | 2,272,032 |

Descriptor selection gets more expensive in both cases. The net saving remains positive after that increase, prediction arithmetic and complete uncomputation. Multiplying by six gives combined-objective savings of 10,100,208 and 13,632,192 against those mixed parents. These are parent-relative savings, distinct from the smaller savings against D.

### Post-selection removal of all models

| Case | Learned gates | Same topology, exact gates | Learned/exact gates | Learned qubits | Exact qubits | Models removed |
| --- | --- | --- | --- | --- | --- | --- |
| Books 1,000/F16 | 8,182,742 | 8,302,706 | 0.9856 | 490 | 354 | 488 |
| Books 4,000/F128 | 21,779,883 | 33,718,035 | 0.6459 | 542 | 376 | 1024 |
| Facebook 4,000/F128 | 25,559,820 | 35,917,836 | 0.7116 | 795 | 568 | 1024 |

These are 3 additional frozen-snapshot diagnostics, requiring 6 full operation counts after selection. They grant no new search opportunity and do not change any selected winner. Tree structure, path widths and ownership are held identical, while all models are disabled and full independent point/range counts and reference checks are repeated. This counterfactual distinguishes learned arithmetic from topology discovery.

Full old/new stage costs, widths, common precision, physical table identities, target/achieved buckets and model coefficients are available in the lossless candidate and stage archives. The decision must consider both same-topology attribution and a separately tuned exact architecture. No field-first novelty, global optimality, universal learned inefficiency, hardware advantage or larger-scale crossover follows from this finite study.
