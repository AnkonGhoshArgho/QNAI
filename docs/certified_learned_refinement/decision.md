# Decision: sound certificates and conditional learned gate savings

Keep `certified-learned` opt-in. The repaired identities and allocator replay establish sound resource accounting for the supported pinned backend. The finite search now finds a genuine learned gate benefit on both 4K real datasets, but it does not establish simultaneous gate/qubit improvement over tuned exact indexing.

| Case | Mixed/tuned-exact gates | Mixed/tuned-exact circuit qubits | Interpretation |
| --- | --- | --- | --- |
| Books 1K/F16 | 1.1348 | 1.3764 | New winner is learned and is dominated by tuned exact |
| Facebook 1K/F16 | 1.1459 | 0.9964 | New winner is exact, with more gates and two fewer qubits |
| Books 4K/F128 | 0.8194 | 1.4263 | Learned gate benefit with 162 additional qubits |
| Facebook 4K/F128 | 0.9057 | 1.3899 | Learned gate benefit with 223 additional qubits |

The two 4K comparisons have equal sixteen-slot end-to-end evaluation budgets and the same generous qubit cap. All gates, physical memory selection and cleanup are included. On their own frozen topologies, removing all models increases the 4K gate objectives from 21,779,883 to 33,718,035 and from 25,559,820 to 35,917,836. Therefore the improvements cannot be explained solely by discovering a cheaper exact topology. These post-selection diagnostics receive no additional optimization opportunity.

Learning on the final D topology is a different experiment. Fixed-topology insertion E never beats D, and its equally post-parent-budget exact control X also keeps D in all four completed groups. Joint layout and coefficient search is needed for the observed 4K result. This is finite evidence for this mechanism, not a proof that insertion can never help or that the new mixed policy globally outperforms exact search.

At the strict balanced-separator qubit caps tested at 1K, the new mixed policy returns exact layouts and loses to D. There is no gate saving at those caps. The successful 4K learned configurations exceed their balanced-separator caps. A fresh strict-cap 4K optimization has not been run, so no equal-small-qubit-budget gain is claimed. The scheduling-only gate/cap ablation has identical outcomes in the tested cases.

## What is established

| Priority | Delivered and tested | Mathematical status | Remaining limits |
| --- | --- | --- | --- |
| P0 | Reproduced both cache orders, repaired compiled identity, independent expanded/full histograms, v1 rejection, fresh historical recheck | Identity sufficiency conditional on canonical SHA256 collision resistance and pinned templates | No universal inference from a finite pilot alone |
| P1 | Separator-first phases, reserved learned interventions, actual compiled-frontier cohorts, multi-generation parents, fixed-topology and exact controls, complete candidate audits | Candidate correctness and full-cost acceptance are checked. Search ordering and coverage are heuristic | Finite beam/proposal/fit budgets. Structural edits may rebuild exact subtrees and miss other mixed descendants |
| P2 | Exact quantized integer constraints, multiple derived precision/coefficient alternatives, independent endpoint certification and serialization/replay | Endpoint constraints are exact. Capped pair processing is only a proposal relaxation | No global fit optimum. Positive varying policy excludes intentional constants. Normalized backend disabled |
| P3 | Exact allocation-event replay, gate/qubit intervals, cap-aware scheduling and Pareto parent categories, fresh strict-cap runs | Exact logical circuit width and live peak for the supported backend | Physical qubits/depth unknown. Strict-cap experiments cover 1K only |
| P4 | Bounded full-fragment retention, compact stage registry, object eviction/certified replay, source checks, profiling, isolated caches and two representative cold repetitions | Exact reuse and replay. External sampled RSS/time guards | No total-process memory theorem or sublinear construction theorem. RSS observation precedes final serialization. Decoder timing is included in fragment emission |
| P5 | Verified SOSD inputs, all seven arms at both declared small cases/datasets, attribution and ablations, terminal outcomes, compact complete evidence | Four primary groups complete. Checked certificates agree with independent full counts | 10K/100K and deferred fanouts not run. One corrected-control retry is explicitly noncold |
| P6 | Proof/algorithm record, detailed result and decision tables, three successive self-reviews, final focused/full tests and branch-only publication | Scope-limited claims and explicit unsupported paths | No field-first novelty or conference-readiness claim |

The original stage cache is unsound even though all 206 previously evaluated pilot predictions agree with fresh P0 counts. The provided irregular trees produce stage costs 2,779 and 2,631. Reusing one for the other changes the combined objective by 888. The corrected identity includes the real ordered prefix widths and physical catalogs. Both insertion orders now reconcile exactly.

For the fresh campaign, 708 finite pre-evaluation predictions are archived, 516 are independently checked, and 192 remain unevaluated. All 516 checked gate and circuit-qubit intervals are exact and contain the full counts. No false bound was found. These include preflight and repeated domains and are not independent statistical samples. The real nested pilot contributes 448 checked predictions. Unsupported/budget-limited behavior is tested separately and remains unknown rather than free.

## Interpretation and next experiment

The useful mechanism is stage-wide optimization. Crossing the complete frontier's correction threshold removes expensive repeated coherent key selection. Reducing shared rescaled coefficient/numerator widths can provide an additional saving. A local error reduction or a shorter tree alone proves neither effect. Descriptor overhead and peak live arithmetic still matter.

These are implementation and resource-analysis contributions relative to this repository. They do not establish field-first novelty. Coherent routing, direct QROM, learned indexing and phase-correct range preparation have prior foundations. This remains a static snapshot with classical offline fitting and fully coherent queries. It is not a demonstrated dynamic transactional index, quantum training system, sublinear native-gate algorithm or measured hardware speedup.

The first next experiment should repeat 4K under fresh strict caps and explicitly relaxed caps, followed by complete matched 10K groups and then 100K if guards permit. A separate budget-32 sensitivity can test whether the tuned exact control closes the gate gap. Do not extrapolate the 4K result to millions of records or call it a crossover: dataset size and fanout both changed between 1K and 4K.

Normalized coordinates are a separate proof task. For a proved active owned interval, low-bit modular subtraction can recover the local coordinate exactly. Coherent base selection, invalid/inactive branches, shared worst widths and cleanup still require a new audited kernel. The current branch deliberately leaves this backend unavailable.

Cold construction is slower for the new mixed policy on the repeated Books 1K case: roughly 31.5 seconds versus 23.0 seconds for D, with about 239 versus 205–207 MiB worker RSS. Counts are deterministic across repetitions. These measurements do not establish a construction-speed advantage or quantum query throughput. The Facebook 4K corrected control required an interrupted 120.03-second attempt plus an 85.21-second successful guarded retry. Its final-attempt selection time alone is not its end-to-end construction cost.

Full details and machine-readable evidence are linked from [results.md](results.md). The existing predecessor branches and the original untracked analytical-report folder remain preserved.
