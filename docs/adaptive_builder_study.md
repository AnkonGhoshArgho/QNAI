# Adaptive builder coverage and resource study

The builder must find useful learned layouts without assuming that learned routing is cheaper. The final choice remains the certified candidate with the lowest sum of point-query and range-query native gate counts. Peak logical qubits break gate-count ties. Both operations include coherent memory selection, prediction, exact correction, record retrieval, and uncomputation. Classical construction is separate from quantum query execution.

The completed [100K Books/Facebook comparison](results/adaptive_builder_100k/README.md) includes all candidate budgets, same-topology controls, and fitting-budget sensitivity checks. The best total gates improve by 12.68% for Books and 6.11% for Facebook among the tested fanouts. Peak qubit use increases.

## Diagnosis of the preceding search

The completed 100K runs evaluated three dense learned layouts per configuration. Their model counts ranged from thousands to tens of thousands. They passed certification. The cheapest dense layout still used more gates than the balanced separator in all six configurations below. These ratios use the sum of point and range native gates.

| Dataset | Fanout | Cheapest dense learned / balanced separator |
| --- | ---: | ---: |
| Books | 16 | 1.178327 |
| Books | 128 | 1.022698 |
| Books | 512 | 1.175546 |
| Facebook | 16 | 1.164936 |
| Facebook | 128 | 1.056045 |
| Facebook | 512 | 1.248125 |

The remaining four evaluation slots explored one local predictor change, one subtree merge, one adjacent-region growth, and one root repartition. Refinement started only from the cheapest seed, typically the separator. The resulting single-node candidate was therefore the cheapest evaluated learned candidate, rather than evidence that other learned candidates could not be certified. The generation and evaluation limits stopped further exploration.

The circuits use shared operations at each tree level. Binary correction rounds depend on the largest correction interval across that level. Adding a predictor at one node can leave the maximum unchanged while enabling reversible prediction arithmetic for the shared operation. A small node-level prediction error is therefore insufficient evidence of a circuit saving. Whole-level and subtree changes need complete cost evaluation.

The previous 1M study used a baseline leaf capacity of 256, while the 10K and 100K studies used 16. The observed model-count change across those sizes is not a controlled size-only comparison. Dense learned layouts were also certified and evaluated at 1M, with higher total gates than the separator in the saved configurations.

## Revised search

The structural seeds cover learned leaf cohorts, a root predictor, a full internal-level cohort, a level of learned subtree collapses, a data-dependent layout, and a separator-only collapsed control. Duplicate structures do not consume circuit-evaluation slots. Where the tree is too shallow to support a family, the generator continues to other available families. Additional seeds include other collapse depths, a fully learned balanced tree, and gap- or residual-driven partitions.

After this initial coverage, exact whole-query costs rank several promising parents. The beam includes the cheapest candidate, the cheapest learned candidate, and the cheapest candidate containing multiple predictors when available. Parents can share an identity, so they are deduplicated. This is an exploration policy. It does not require the final index to contain predictors.

Refinement interleaves level-wide model changes, subtree collapse, contiguous model cohorts, and splitting terminal regions. It also uses certified correction bounds to identify the nodes that prevent a reduction in the shared binary-search round count. Those regions can be split in a separate candidate. Other candidates disable the models that determine the shared fractional precision, or models whose bounds do not reduce their local binary-search round count. These changes are proposals, not assumed improvements. Neighborhoods of different parents are visited in turn. Each accepted candidate is certified and receives complete point and range resource counts. No unvalidated prediction-error or local-gate estimate determines final acceptance. More than one refinement round can be requested. All work remains bounded by proposal, model-fitting, and complete-evaluation budgets.

The existing rational fit and automatic precision policy are unchanged. No key normalization, reduced input width, truncated correction interval, measurement-dependent route, or dataset-specific tree setting is introduced. A model that cannot satisfy its declared certificate is rejected with its reason. The separator remains available if models are expensive or fitting budgets run out.

## Reproducible comparison

```sh
cd /path/to/QNAI
./run_qnai.sh builder-study \
  --datasets books facebook \
  --records 100000 \
  --fanouts 16 128 512 \
  --leaf-capacity 16 \
  --candidate-budgets 8 16 32 \
  --reference-run runs/adaptive_books_facebook_100k_builder_fixed \
  --output runs/adaptive_builder_diversity_100k
```

`--reference-run` is optional. When supplied, compatible completed operation profiles are imported only after checking historical checksums, source fingerprints, selection context, and frozen snapshot identity. The legacy 8-candidate search must reproduce the saved candidate set, selection, gate counts, and peak qubits exactly. Larger legacy budgets execute the preceding generation and refinement algorithm with those budgets. They do not reuse a smaller-budget selection as if it were a larger search.

Both builders use the same verified SOSD files, 100K source-ordinal sample, original key widths, payloads, point/range workload, compiler, memory backend, error budget, and resource limits. There are 36 builder selections and 72 selected-operation comparisons. Each selection is compared with the same-fanout balanced separator and the matching legacy budget. Pure separator restructuring is labeled separately from a learned gain. Gate reductions accompanied by increased qubits are resource trade-offs.

`ratios.csv` and `summary.json` contain the complete comparison. Each case has a `selection.json` with all evaluated circuits and a search audit containing generated, rejected, duplicate, certified, and evaluated proposals. Unavailable costs are null. They do not become zero. Frozen-circuit cache entries contain full cost profiles with checksums, rather than dataset copies or expanded circuits. The cache binds actual tree nodes, fitted coefficients, path widths, record/workload identity, circuit sources, installed compiler-library versions, backend, and accuracy. It excludes search budgets because those do not alter an already frozen circuit.

After the study, run the following attribution check:

```sh
.venv/bin/python -m scripts.analyze_builder_study runs/adaptive_builder_diversity_100k
```

For each distinct selected learned layout, this removes all predictors while keeping its topology, record partitions, and path widths fixed. Complete point/range circuits are then counted and validated. The results in `matched_topology_controls.json` distinguish prediction savings from layout changes. These diagnostic controls are evaluated after selection, outside the search budget, and cannot change the selected candidate.

Repeat the same command to resume after an interruption. Settings and source files must remain unchanged. A study lock prevents concurrent writers. These measurements are logical gate and qubit counts for the current circuit templates. They are not QPU throughput measurements or full 100K-record statevector executions.

## Validation

The implementation retains the existing exact and coherent circuit checks. New tests cover structural coverage under a small candidate budget, refinement from a multi-predictor parent when the separator remains cheaper, explicit fitting and certificate rejections, cross-budget resource-cache reuse, cache corruption, exact ranks and frozen certificates on empty and duplicate-heavy inputs, and complex-amplitude point/range execution with clean work registers.
