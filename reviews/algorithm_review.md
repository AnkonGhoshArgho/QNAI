# Independent algorithm and circuit review

Reviewed on 16 December 2026 against the revision 6 architecture.

This reviewer implemented `model.py`, `adaptive.py`, and their model and adaptive
construction tests. Those files are not claimed as independently reviewed
evidence here. Other reviewers must cover that implementation. This independent
review covers the separately implemented query circuits, planner, construction
integration, workload generation, and benchmark orchestration, together with the
additional independent regression tests described below.

## Findings and disposition

| Finding | Disposition |
| --- | --- |
| Initial compute/copy/uncompute ordering moved output copying after helper cleanup. | Fixed by retaining copying in place and appending the inverse of the bounded compute interval. |
| A binary correction probe initially included the answer bit it was about to change. | Fixed. Probe computation uses only previously determined higher answer bits. |
| Correction indices were wider than their comparison bounds. | Fixed with an explicit clean zero extension for the bounds. |
| The initial local-rank kernel dereferenced a missing model in separator mode. | Fixed. Separator nodes use the full exact local interval. |
| Empty ranges could otherwise read record zero into the output. | Fixed with a nonempty-controlled record-memory address. |
| The range API initially used an accuracy default different from the snapshot configuration. | Fixed. An omitted accuracy argument uses the frozen configuration. |
| Retained preparation controls could overlap earlier rank scratch that a later inverse replays. | Fixed. The retained controls now use fresh physical wires, and a regression verifies that query cleanup does not touch them after the final real-part lift. |
| Reusing an output directory could mix a rejected rerun with old snapshots or circuits. | Fixed. The planner, candidate evaluator, and CLI require a new or empty output directory. |
| Repeated range calls initially reused the entire application error allowance for each call. | Fixed. The planner divides the allowance across range calls and checks the composed state-error bound. |
| Construction could exceed circuit caps before a post-emission check. | Fixed. The emitter now checks logical gates and physical qubit allocation incrementally. |
| Evaluating every separator candidate before learned candidates could consume the candidate budget. | Fixed. Evaluation interleaves the techniques, beginning with a separator, and reports counts for each. |
| An existing process alarm could be silently replaced by a candidate timeout. | Fixed. Bounded construction now explicitly rejects replacement of an active timer. |

Duplicate handling uses the earliest eligible child at separator equality. Every
correction interval counts candidate ranks inclusively while reading its keys in
the corresponding half-open interval. Sentinel and invalid threshold branches
leave the retained path zero. Point lookup preserves an arbitrary answer word
through XOR and distinguishes a present zero-position, zero-payload record using
the found bit.

## Additional independent checks

The following command passed all seven additional tests:

```sh
PYTHONPATH=qnli_v3 qnli_v2/.venv/bin/python -m pytest -q qnli_v3/tests/test_review_algorithms.py
```

The run completed in 28.87 seconds. It covered deterministic randomized records,
large gaps, duplicate runs, non-power-of-two fanout patterns, early leaves,
direct memory and three tile layouts, scalar rank sentinels and invalid inputs,
complete private-wire comparison, and true inverse execution. It also checked
64-bit logical rank and point circuits at unsigned boundaries with nonzero
initial point outputs.

A coherent range test mixed a full range, a duplicate-only range, an empty
range, and a reversed range. Its amplitudes had different complex phases and
were correlated with an untouched reference bit. The comparison used the full
state without phase alignment and included every private wire. It stayed within
the requested state-error bound. Removing the point found-output gate was a
deliberate mutation, and the reference comparison detected it.

The shared-descriptor backend received a separate read-only source audit and six
additional independent tests, which passed in 4.58 seconds:

```sh
PYTHONPATH=qnli_v3 qnli_v2/.venv/bin/python -m pytest -q qnli_v3/tests/test_review_shared.py
```

These tests exercise a frontier with genuinely different selected model
precisions and negative intercepts, every widened threshold on that fixture,
complete rank/path/private-wire comparison, and inverse execution. They also
exercise invalid prefix descriptors, arbitrary output words, copy controls,
learned and separator point lookup, 64-bit maximum keys and sentinels, and
coherent range branches with duplicates and empty results. The source audit
checked common-precision rescaling, signed numerator and error widths, composite
prefix/key addresses, probe history, and compute/copy/uncompute ordering. No
additional correctness defect was found in this backend.

Eight independent planner and CLI regressions also passed in 0.88 seconds:

```sh
PYTHONPATH=qnli_v3 qnli_v2/.venv/bin/python -m pytest -q qnli_v3/tests/test_review_planner.py
```

They check preservation of existing output artifacts, process-alarm restoration
and rejection of nested active timers, finite-budget evaluation of both
techniques, incremental circuit-cap rejection, application-error allocation over
repeated range calls, unmodified JSON source keys and source hashes, and rejection
of an unverified Books source. The timeout is a process signal guard. It is not
a separate operating-system memory sandbox or a proof that every external native
library call responds immediately to Python signals.

Within this finite scope, the reviewed logical query circuits and planner
contracts passed. Native numerical certification, large real-data behavior, and
performance conclusions require their separately recorded validation.

The final CLI precision-profile and frozen-replay changes were reviewed after
the main audit. Individual precisions remain eligible alongside the mixed
profile, so an expensive mixed layout cannot hide a cheaper feasible singleton
profile. Separator precision duplicates are omitted because they contain no
predictor. Replay checks recorded source and snapshot hashes, restores the saved
native rotation gate sequences, revalidates their interval bounds, and compares
actual emitted resource counts and depths. These are offline construction steps
and introduce no classical routing during a quantum query. The three targeted
CLI/replay regressions passed in 1.55 seconds. No additional issue was found.

## Adaptive architecture integration review

The final construction round adds arbitrary contiguous layouts, mixed learned
and exact nodes, variable node fanouts and leaf spans, local precisions, local
window constraints, finite data-dependent proposals, and complete-circuit cost
refinement. This reviewer implemented the model and adaptive proposal modules.
Their own tests passed, but those results are implementation validation rather
than independent review. The independent checks here concern the root agent's
integration of those APIs and the separately implemented circuit backends.

| Integration finding | Disposition |
| --- | --- |
| Reserving refinement slots could prevent a later feasible initial candidate from being evaluated when every initial seed was rejected. | Fixed. The planner releases the reserved slots to initial candidates when no feasible refinement seed exists. An independent regression checks the evaluation order and the selected original candidate ID. |
| Refinement could recompile its unchanged seed because adding explicit layout metadata changed its candidate identifier. | Fixed. The planner recognizes the unchanged root layout and reuses its frozen complete-circuit result. An independent regression verifies that a one-candidate refinement allowance is spent on a new neighbor. |
| Direct-memory construction ignored an explicitly requested counting correction kernel. | Fixed. Direct candidates preserve the requested correction choices. |
| The maximum construction depth was checked during proposals but not retained in the emitted candidate configuration. | Fixed. The candidate and snapshot configuration retain the depth limit. |
| The workload seed accepted values that did not provide the intended deterministic integer provenance. | Fixed. Nonnegative integer seeds are required, excluding Booleans. Independent tests also check actual match counts when records contain duplicates. |
| CLI refinement counted its cached seed against the allowance intended for new compiled neighbors. | Fixed. The CLI includes one additional callback allowance for its cached seed, while the global compilation cap remains authoritative. An independent regression checks a refinement budget of one. |
| Reusing a generator of benchmark sizes could silently omit sizes for later sources. | Fixed. The sizes iterable is materialized before the source loop. An independent regression checks two sizes across two sources. |
| Legacy Books loading duplicated an older ingestion path rather than the new verified-source sampler. | Fixed. Both entry points use the identity-bound sampler. An independent regression checks delegation and positive sample-count validation. |

The new independent file contains fifteen regression cases. Together with the
existing workflow and CLI replay checks, the following command passed all
twenty-eight tests in 5.58 seconds:

```sh
PYTHONPATH=qnli_v3 qnli_v2/.venv/bin/python -m pytest -q qnli_v3/tests/test_adaptive_review.py qnli_v3/tests/test_workflows.py qnli_v3/tests/test_cli_replay.py
```

Six parameterized cases check an irregular tree with an early leaf, mixed exact
and learned nodes, different local precisions, duplicate keys, and nonzero
initial outputs. They execute every key in the fixture domain using path,
global-node-ID, and level-node-ID traversal with both binary and counting
correction. Every physical wire is compared with the integer reference. These
are phase-free logical circuit checks, not native phase-synthesis checks.

The same file independently checks all four benchmark arms, selection of the
cheapest evaluated candidate in each arm, and the five matched ablations for
each selected arm. A deliberate change of the learned model in an ablation is
rejected by the frozen-node comparison. Planner and benchmark orchestration
tests use controlled evaluator fixtures where appropriate. Those fixtures test
selection, caching, budgets, and freezing, not measured resource performance.

The source audit found that benchmark selection uses actual complete-circuit
native gates, peak qubits, depth, classical storage, and the canonical identifier
in the specified tie order. The benchmark records its finite evaluation caps
and omitted candidates. Ablations hold node spans, node modes, and coefficients
fixed and reject a mismatch. Verified real-source sampling binds its cache to
the official source identity and to the unchanged file identity. It preserves
the source keys and uses source ordinals as payloads. Workload generation is
offline and does not introduce classical routing into the query circuit.

Adaptive proposal scores and model residual widths do not establish a resource
gain. The planner accepts improvements using the complete emitted circuits.
The finite search can keep an exact separator candidate when learned candidates
are more expensive, and the implementation makes no global-optimality claim.

## Scope

The tests establish finite executable evidence, not a proof for every dataset or
compiler. The 64-bit checks execute logical permutation gates rather than a
dense statevector. Native phase synthesis and its error certificate are the
subject of a separate reviewer. This review makes no claim of measured hardware
throughput, large-dataset simulation, or a resource improvement over separators.
