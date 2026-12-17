# Adaptive builder results on 100K SOSD records

The revised builder finds lower-gate learned layouts on both real datasets. Its selected learned layouts use more peak logical qubits. The gain comes from reducing shared correction costs after isolating difficult regions.

Both builders use the same 100K source-ordinal sample, native key widths, payloads, point/range workload, circuit templates, memory backend, and accuracy. Books uses 32-bit keys and Facebook uses 64-bit keys. Payloads are 32-bit source ordinals. The balanced separator has a maximum leaf capacity of 16. No key normalization or synthetic benchmark records are used.

## Gate and qubit ratios

Gate totals add the complete point circuit and the complete range circuit. Peak qubits take the larger count across those operations. Ratios below use the balanced separator at the same fanout. A value below one means fewer resources. The existing builder selected the same costs at budgets 8, 16, and 32.

| Dataset | Fanout | Existing gates, budget 32 | Revised gates, budget 8 | Revised gates, budget 16 | Revised gates, budget 32 | Revised peak qubits, budget 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Books | 16 | 1.000000 | 0.860126 | 0.828917 | 0.828917 | 1.465909 |
| Books | 128 | 1.000000 | 1.000000 | 0.873232 | 0.873232 | 1.458525 |
| Books | 512 | 0.853508 | 0.559719 | 0.559719 | 0.559719 | 1.408578 |
| Facebook | 16 | 1.000000 | 0.865819 | 0.843652 | 0.843652 | 1.434921 |
| Facebook | 128 | 1.000000 | 1.000000 | 0.938913 | 0.938913 | 1.420128 |
| Facebook | 512 | 0.855238 | 0.561554 | 0.561554 | 0.561554 | 1.382911 |

The existing builder's improvement at fanout 512 is a separator-only restructure. It contains no learned nodes. At fanout 128 and budget 8, the revised builder selects the original separator fallback. The other revised entries select learned layouts.

![Gate and qubit ratios across candidate budgets](builder_budget_ratios.png)

The [complete operation table](complete_budget_ratios.csv) gives separate point/range counts and ratios. The [primary table](ratios.csv) preserves the initial fitting allowance and its actual evaluation counts.

## Comparison against the best separator

The smallest absolute gate total among the tested fanouts uses fanout 128 for both datasets. Comparing these winners with the best balanced separator avoids treating the largest same-fanout percentage as an overall improvement.

| Dataset | Best separator total gates | Revised total gates | Gate reduction | Separator peak qubits | Revised peak qubits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Books | 843,989,250 | 736,998,564 | 12.68% | 434 | 633 |
| Facebook | 881,456,736 | 827,610,810 | 6.11% | 626 | 889 |

Increasing the candidate budget from 8 to 16 improves the best gate result. Increasing it to 32 leaves the selected costs unchanged in this matrix. This is a bounded-search observation and does not establish an optimum.

At budget 32, the revised learned-node counts are 65,535, 15,871, and 511 for Books, and 65,535, 15,315, and 511 for Facebook, in fanout order. Maximum tree heights are 5, 3, and 2, compared with separator heights of 4, 2, and 2. The gate reductions therefore do not establish a reduction in maximum tree height or circuit depth.

## Why the preceding builder missed these layouts

The preceding builder certified and evaluated dense learned layouts. Their complete circuits cost more than the separator. Certificate failure did not explain the single-node winners in the earlier 8-candidate runs. Candidate ordering and refinement from only the cheapest seed left useful mixed layouts unexplored.

The revised search covers predictor cohorts at different levels, subtree collapses, and separator controls. Its refinement identifies the regions that determine the largest correction interval at a shared circuit stage. Splitting those regions can reduce the number of expensive full-catalog probes. The full cost includes their extra traversal, coherent selection, prediction arithmetic, and cleanup.

For every distinct selected learned layout, a control removes all predictors while preserving the tree, record partitions, ownership intervals, and path widths. Learned point/range circuits use 15.3% to 36.1% fewer gates than those same-topology controls. This supports a prediction benefit in addition to layout changes. See the [control results](matched_topology_controls.json).

## Fitting-work limits

The primary study permits one million model fits across diverse search, or per phase in the preceding builder. The 512-way revised searches completed 30 and 29 of their 32 permitted candidate evaluations for Books and Facebook before fitting work ran out.

Matched checks raise the fitting allowance to four million for both builders. All 32 candidate layouts are evaluated in these checks, and the selected layouts, gates, and peak qubits remain unchanged. The completed-budget table uses these paired checks wherever the primary evaluation budget was incomplete. Its `evidence` and `model_fit_limit` columns identify the source of every row. Both original studies and their candidate records remain preserved under [fitting-budget checks](fitting_budget_checks/).

## Correctness and evidence

All 667 evaluated layouts in the primary study passed their classical correctness checks. There were no certificate rejections. The 118 recorded work-limit rejections describe fitting-budget limits. They do not indicate incorrect answers.

The experimental builder passed 299 unit tests and eight subtests. Tests cover coherent execution, phase handling, cleanup, exact rank correction, native-count parity, cache integrity, and work-budget fallback. Every original 8-candidate result was reproduced for both datasets and all three fanouts. The largest selected range-state error certificate is below the requested tolerance of 1e-10.

The 100K resource counts use exact symbolic emission of the existing circuit templates and the same native compiler policy. Small circuits receive coherent execution checks. The 100K circuits were not statevector-simulated. Hardware execution, throughput, and exact large-circuit depth are not measured.

The [compressed candidate audit](candidate_audit.jsonl.gz) contains search summaries and every recorded generated, rejected, duplicate, certified, and evaluated proposal. Records include model counts, heights, correction bounds, operation costs, and rejection reasons. The [provenance file](provenance.json) binds the source hashes, library versions, dataset checksums, record/workload fingerprints, and evidence files. Dataset copies and expanded circuits are excluded.

The experiments use builder commit `6fbe29b`. The complete experiment and evidence workflow is preserved at commit `6756228`, which has identical builder sources. Check out that revision to resume the saved study under its strict source guard. Later reporting changes expose the effective work limits without changing candidate selection or circuit costs. See the [method and run commands](../../adaptive_builder_study.md) to reproduce the comparison.
