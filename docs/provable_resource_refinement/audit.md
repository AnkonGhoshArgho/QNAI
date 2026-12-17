# Reviewed-base audit

Base: bfadd9772b3b33bcfec7fd4a24ad0d05f9ea527e. GitHub fix/adaptive-index-builder was checked and matched this SHA. The research branch is research/provable-resource-refinement, in a separate worktree. The original uncommitted analytical report remains in its original checkout. Main and the fix branch are preserved.

Initial research-worktree status: clean. No applicable AGENTS.md was found. Dependencies use requirements.lock. Environment: macOS 26.6.2 arm64, CPython 3.12.16, Qiskit 2.6.2, NumPy 2.5.4, SciPy 1.18.1, mpmath 1.3.0, pytest 9.2.0.

Baseline supported verification:

~~~sh
QNAI_PYTHON=/Users/classroomservices/Quantun_Research/QNAI/.venv/bin/python ./run_qnai.sh verify
~~~

Exit 0: 300 tests and 8 subtests passed in 73.83 seconds. No baseline failure.

## Existing guarantees

- model.py: Predictor.certify, plateau_points, resolve_precision, build_snapshot, and Snapshot.frontier implement quantized, all-threshold certification, automatic slope precision, contiguous ownership, and promoted early leaves.
- circuits.py: forward_rank, build_point, and build_range preserve sentinel handling, arbitrary-target point XOR, first duplicates, inclusive range boundaries, coherent empty branches, and inverse cleanup.
- shared.py: shared_frontier_rank lines 198–204 selects internal nodes before the terminal stage and all promoted leaves at the terminal stage. Unreachable owned intervals are not silently removed from its compiled catalog.
- shared.py lines 205–229 rescales coefficients to the maximum fractional precision and derives shared coefficient, signed numerator, signed error, and descriptor widths. Maximum fractional precision alone is not a complete width statistic.
- shared.py lines 267–309 uses the maximum certified correction-key interval and emits bitlength(maximum) rounds in direct/binary mode. Each round has its own address arithmetic. Equal probe cost is not assumed.
- counting.py: _count_qrom and count_resources use explicit sparse-decoder statistics, actual native Toffoli decomposition, certified rotations, and true-adjoint accounting. Total native instructions differ from T count.
- adaptive_build.py: select_snapshot evaluates both complete operations and retains a feasible separator fallback, with gate sum then peak qubits then canonical identity as the selection key.
- profile_cache.py binds frozen models and records to circuit sources and installed compiler dependencies. Historical search results are not newly predicted bounds.

## Gaps motivating the opt-in policy

- layout_search.py lines 134–136 skips all-separator stages when collecting bottlenecks. Lines 142–143 restrict correction blockers to splittable leaves. These are heuristic action filters, not the mathematical blocker set. Internal, singleton, and exact nodes must still be identified.
- The existing maximum-fractional-precision group does not characterize rescaled accumulator or descriptor-width blockers.
- Existing refinement ranks parents using complete point/range costs. It has no sound pre-full-evaluation resource certificate and does not quantify each shared probe separately.
- Existing search coverage is intentionally finite. The requested work must preserve this policy for reproducibility and introduce a separate explicit policy.

These heuristic gaps do not invalidate existing answer correctness. Subsequent corner-case testing found one pre-existing workflow bug: crossover.py make_workload indexed an empty record array. The quantum empty-dataset contract already worked. The repair defines empty-data workloads and leaves nonempty workload generation unchanged. A new regression covers this path.

The new policy's first integration test also caught a snapshot-binding mismatch in its baseline prediction: replacing layout-report metadata before analysis produced a different snapshot hash from the exact evaluator's baseline. The new policy now analyzes the unchanged supplied baseline snapshot. This was introduced during development and fixed before the pilot.

The first real-source pilot attempt passed native/coherent preflight, then stopped before any performance row because the new sampler compared the crossover helper's metadata list with the dataset verifier's metadata tuple. The values matched. The shared sampling guard now normalizes both representations and has a real file-mutation regression. That stopped attempt is retained separately and is not a performance result.

## Minimal modification

Add a complete stage/bucket API, exact direct-QROM statistics, a compiler-derived fragment ledger, pre-evaluation certificates, and an opt-in search using those certificates. The ledger will count independent shared-stage fragments and reuse a topology-independent operation shell. Full candidate point/range counting remains the independent acceptance oracle. Unsupported kernels remain unknown. Qubit feasibility remains a separate obligation. Preserve diverse and legacy candidate behavior and every existing circuit kernel.
