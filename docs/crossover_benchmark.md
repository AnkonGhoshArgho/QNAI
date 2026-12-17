# Adaptive real-data crossover benchmark

This benchmark searches for observed resource trends and sustained crossover points. It does not assume that QNAI will outperform separator routing. It preserves the current quantum query architecture and the corrected automatic predictor precision.

The default `--layout-policy adaptive --adaptive-search diverse` covers level-wide predictor cohorts, learned subtree collapses, data-dependent layouts, and separator-only controls before refining several promising layouts with complete circuit costs. It can replace a subtree with a certified learned leaf containing more records than the fallback leaf capacity. `--leaf-capacity` controls separator leaves and the generator's correction-window target, rather than imposing a fixed record count on learned regions. The requested fanout controls candidate internal branching. The preceding adaptive search remains available through `--adaptive-search legacy`. The original fixed-tree experiment remains available through `--layout-policy fixed`.

Selection minimizes the sum of one point-query circuit and one range-query circuit, with peak qubits breaking gate ties, subject to the declared resource limits. This is a public workload objective, not a fit to the sampled query answers. All descriptor selection, arithmetic, correction, record retrieval, and uncomputation remain in the counts. Per-operation qubits and gates can trade off. The separator fallback is evaluated first. Selecting it is reported as fallback, not a learned-index improvement.

`--adaptive-candidates` limits complete-circuit evaluations, including fallback. Diverse search initially reserves up to seven distinct structural seeds, then refines multiple parents selected using exact point-plus-range costs. The beam retains the cheapest learned candidate and the cheapest candidate with multiple learned nodes when available. This controls exploration only. Final selection can always choose a separator. Remaining seed families fill unused slots when neighborhoods are exhausted. `--adaptive-model-fits` bounds all fitting in diverse search, while legacy search applies the limit separately to generation and refinement. `--adaptive-refinement-steps` controls refinement rounds. These are work budgets, not dataset assumptions. Candidate reports are saved in `adaptive_selection.json`, with an incremental audit under `selection_checkpoints/candidate_audit.json` for diverse search. They include rejected and duplicate proposals, reasons, heights, model counts, certified correction bounds, complete operation costs, and selection identity. The search is finite and heuristic, with no optimality guarantee.

Adaptive comparisons require identical records, workload, memory backend, output contract, and accuracy, while allowing different topology. Fixed comparisons additionally require identical topology. New runs require a new output directory. Scientific source changes deliberately prevent resuming old fixed-tree results under the adaptive implementation.

## Run

From this checkout:

```sh
cd /path/to/QNAI
.venv/bin/python -m pip install -r requirements.lock
./run_qnai.sh crossover --output runs/crossover_books_facebook
```

The defaults use the existing verified SOSD Books and Facebook files in the sibling `qnli_v2/data/sosd` directory. In another checkout, specify their locations:

```sh
./run_qnai.sh crossover --books /path/to/books_200M_uint32 --facebook /path/to/fb_200M_uint64 --output runs/crossover_books_facebook
```

The initial cumulative wall-time budget is 1,800 seconds. The scan doubles from 1,024 through 1,048,576 records, with fanouts 16 and 64 and a fallback leaf capacity of 16. It alternates datasets and fanouts at each size. Each architecture has one point-query and one inclusive range-state circuit per configuration. Range output is a uniform state over matching records, with the existing empty-range contract and total state-error budget of `1e-10`.

Each worker has a five-minute timeout and an 8 GiB RSS ceiling. There is no default native-gate ceiling. Exact symbolic totals above explicitly configured qubit/gate ceilings remain in the results and carry an over-limit status. A resource-limited configuration is not presented as feasible.

Use `--sizes` to supply exact record counts instead of doubling. The following starts a separate study at 1.5 million records and tests every half-million increment through 4 million:

```sh
./run_qnai.sh crossover \
  --sizes 1500000 2000000 2500000 3000000 3500000 4000000 \
  --fanouts 16 64 --leaf-capacity 16 \
  --time-budget 28800 --case-timeout 1800 \
  --confirm-subset \
  --output runs/crossover_books_facebook_1p5m_to_4m
```

These are decimal record counts. Explicit sizes must be positive and strictly increasing. They override `--initial-size` and `--max-size`. Every listed size remains scheduled even if a gate crossover appears earlier. Time and resource limits can still interrupt the study. This command allows eight cumulative hours, thirty minutes per worker, and the same 8 GiB per-worker RSS ceiling. These limits are allowances, not runtime predictions. It preserves the existing query circuits, matching rules, source files, sample seed, training policy and resource accounting. Earlier smaller samples are prefixes of the new sampling stream, and the completed smaller study stays in its original folder.

Resume this study by repeating its sizes and other scientific settings, replacing `--output` with `--resume`, adding `--retry-incomplete`, and increasing the cumulative time budget when necessary. Older studies retain their original source fingerprints. Updating the runner does not relabel their saved evidence or bypass source-version checks.

## Matching and sampling

The source files must match the official SOSD sizes, headers and checksums. Values retain their native 32-bit Books or 64-bit Facebook representation. Payloads are original source ordinals in 32 bits. No key normalization, hand-selected key interval, synthetic dataset or rescaling is introduced.

A seeded sampling-without-replacement stream generates source ordinals. The first N ordinals define the N-record subset. Sorting those ordinals preserves source order. Every larger subset contains its smaller predecessors. This stream is prefix-stable even if its requested maximum length changes. Pool hashes are saved and verified on resume.

Both architectures use identical direct coherent QROM, binary correction, path traversal, payloads and query interfaces. Adaptive selection can change partitions, node counts, learned placement, region sizes and height. Topology fingerprints retain those differences for inspection rather than rejecting valid adaptive comparisons. In fixed mode, both trees have identical spans, separator tables and owned intervals, and a topology mismatch prevents a ratio. Automatic precision prevents positive-slope underflow. `--precision` supplies only its minimum precision.

Training is the existing deterministic exact-rational classical fit derived from the reversible predictor equation. Adaptive construction fits candidate models before choosing a frozen snapshot. Selection time is included in the one-time classical build duration and excluded from quantum query gate counts. Query execution does not train models. A resumed incomplete worker repeats deterministic construction before continuing. This setup does not claim quantum training.

## Resource counting and validation

Shared prediction multiplies the unsigned query and coherently selected nonnegative coefficient using controlled reversible register additions. For accumulator width t, each coefficient bit j adds x times 2^j modulo 2^t. This is exactly the same modular product as the previous bit-pair increment implementation. The signed intercept is still loaded in two's-complement form, and the existing overflow bounds, clipping, correction certificates and inverse cleanup remain in force. The multiplier preserves its query and coefficient registers and returns its carry workspace to zero. This change does not normalize keys or alter model precision.

The count-only backend runs the existing circuit builders in a separate process. It records compressed representations of multi-controlled X gates, constant additions and sparse QROM. These representations summarize exactly the gates emitted by the current implementation. They do not replace the query algorithm or reduce its gate count. Allocation follows the existing allocator. Repeated inverse sections preserve their original gate order.

Native accounting uses the same seven-T exact Toffoli template and the same paired Clifford+T rotation synthesis and error allowance as `native_compile`. No cancellation or hardware mapping is introduced. The preflight compares native gate histograms, logical gate counts, qubits, T-count, native depth and T-depth against actual small Qiskit circuits for both architectures and both query types. Additional tests compare the full logical gate sequence for the compressed primitives and point circuits.

For k controls, the existing clean-work multi-controlled X emits `2k - 3` Toffolis and uses `k - 2` temporary wires when k is at least three. Constant addition sums these chain costs over the same set bits and target positions as the original emitter. Sparse QROM counts the same trie edges and data-word one bits. Each zero-selector edge contributes four X gates. Each first-level edge contributes two controlled-NOT gates, and each deeper edge contributes two Toffolis. A data-word one bit contributes a controlled-NOT, or X when there are no address wires. Inverse sections reverse the original logical sequence. These identities are checked against emitted gates.

Preflight also checks the 64-bit positive-slope repair. Small complex query superpositions check relative phases, arbitrary point-output XOR, external-reference correlations, empty and reversed ranges, duplicates, and private-wire cleanup. Point circuits also undergo native complex-state evolution. Range logical evolution and native synthesis error certificates are checked. Full native evolution of large range circuits is not claimed.

At every real-data size, every model certificate and plateau endpoint is checked against integer rank. Whole-query references cover present and absent keys, duplicate and domain boundaries, full, singleton, reversed and variable-selectivity ranges. Sizes up to 4,096 additionally check every key and its neighboring thresholds. Larger whole-query checks are sampled. Signed numerator bounds cover the entire native input domain. Certificates establish exact rank correction independently of whether a predictor is useful.

Gate counts, T-counts, qubits and component totals are exact for this compiler policy. Depth requires streaming the native gate schedule. By default, this additional work is performed only for circuits with at most 2,000,000 logical gates. Above that ceiling, depth and T-depth are null with an explicit status and safe bounds. Primary gate, T-count and qubit totals remain complete. Use `--depth-work-limit 0` to request exact depths without that ceiling, subject to the time and RSS budgets. Missing depths do not become zero or estimated measurements.

Component totals partition native gates into QROM, prediction, correction/rank, range preparation and other interface/arithmetic work. The correction/rank category also includes shared routing bookkeeping. Adjoint replay is a separate overlapping diagnostic, including inverse arithmetic. It must not be added again to component totals. QROM forward count-emission/catalog-accounting time and total symbolic accounting time are classical construction costs. They are not physical query latency or throughput. Throughput remains explicitly unmeasured.

## Thresholds

Every ratio is learned cost divided by separator cost. Positive trends require two consecutive dataset doublings with an absolute ratio decrease of at least 0.01 at each step. The report also retains unfiltered decreases. A gate crossover requires a ratio below one at N and at 2N. Its bracket is the preceding completed doubling at or above one through N, when available. A crossover already present at the smallest tested size has no observed left bracket. Missing comparisons break confirmation chains. No monotonicity beyond the observed sequence is assumed.

Point and range thresholds are independent. In the default doubling scan, a dataset/fanout series stops growing after both have a confirmed native-gate crossover. The time and resource budgets can stop evaluation earlier. Unrun, failed and over-limit configurations remain visible. Gate savings accompanied by increased qubits are explicitly marked as a trade-off.

With `--sizes`, trend and crossover checks use consecutive entries in the declared schedule. A positive trend still requires two successive absolute ratio drops of at least 0.01. A crossover requires ratios below one at two consecutive scheduled sizes. The bracket uses the immediately preceding scheduled size when its ratio is available and at least one. Missing or invalid comparisons break these chains. This confirmation is distinct from confirmation at N and 2N and is labeled `explicit_schedule` in the results. It does not imply a crossover at untested sizes. All explicitly requested sizes remain scheduled after a crossover.

`--confirm-subset` repeats important gate crossover sizes with the independent seed `sample_seed + 1`, if budget remains. It does not turn a single dataset into independent population evidence. Intermediate bracket refinement is not automatic. The observed bracket remains explicit.

## Builder reuse and progress

QROM tables are copied into immutable prepared tables. Decoder counts, sorted nonzero rows, table hashes, and bank layouts are reused across probes. Decoder metadata is computed from adjacent sorted addresses without materializing a set of every trie edge. The emitted gates and allocated query workspace remain unchanged.

Adaptive construction evaluates certified snapshots as they become available and reuses their certification during refinement. It stops generating layouts when its layout budget is full. A matching completed separator result supplies the fallback cost. The chosen candidate's existing counts supply the final operation rows, avoiding another circuit construction. Cached construction times are labeled separately and do not represent quantum execution speed.

The [builder comparison study](adaptive_builder_study.md) evaluates legacy and diverse search with budgets of 8, 16, and 32. Its shared frozen-circuit cache also reuses identical evaluations across search budgets and builders. Cache identities include the complete compiled tree and model coefficients, record and workload fingerprints, path widths, circuit sources, installed compiler-library versions, memory settings, and accuracy. Search-budget changes alone do not invalidate a frozen circuit cost. Cache checksums, source guards, and fresh exactness checks remain mandatory.

Each worker writes `progress.json` and embeds the same stage in `heartbeat.json`. Progress also appears in `workers.log`. Candidate operations are saved atomically under `selection_checkpoints/<layout-id>/point.json` and `range.json`, with a checksum and a context containing source hashes, records, workload, configuration, and limits. Resume under identical sources and settings reuses completed candidate operations, including a point result saved before an interrupted range evaluation. An incompatible or corrupted checkpoint is rejected. These files contain counts and metadata, not dataset copies or expanded circuits.

The builder fix requires a new study directory when replacing an older implementation. Existing runs retain their original provenance and are not relabeled with new source hashes.

## Results and resume

Each operation's complete gate and qubit totals are saved atomically before optional exact depth scheduling. If that scheduling is interrupted, the saved counts remain usable and its depth status stays pending. `--retry-incomplete` permits retrying those pending depths. The output contains:

- `results.json` and `results.csv`: complete raw rows and scalar metrics.
- `ratios.json` and `ratios.csv`: matched resource ratios.
- `thresholds.json` and `thresholds.csv`: trend/crossover findings for each metric.
- `ratio_native_gates.svg`, `ratio_peak_qubits.svg`, `ratio_t_count.svg` and matching PDFs: standalone Matplotlib ratio plots.
- `components.csv`: component gate totals and overlapping adjoint-replay counts.
- `cost_explanations.json` and `cost_explanations.csv`: normalized component overheads and an exact additive decomposition of each observed gate-ratio change.
- `configuration_status.json` and `configuration_status.csv`: planned configuration coverage, including unrun cases.
- `preflight/validation.json`: fresh counting, precision and coherence validation.
- `runtime.json` and `workers.log`: elapsed time, limits, failures and skipped work.
- `conclusions.txt`: finite-sample findings and their limits.
- `cases/...`: operation metrics, reference workloads, compact correctness reports, arithmetic widths, correction bounds, compiled probe rounds and catalog-size metadata.

The script prints progress when each architecture starts. Completed operation totals appear in `workers.log`. Another terminal can inspect progress with `tail -f runs/crossover_books_facebook/workers.log`.

Resume with the same scientific settings. Increase the cumulative time budget explicitly when more time is wanted:

```sh
./run_qnai.sh crossover --resume runs/crossover_books_facebook --time-budget 3600 --retry-incomplete
```

Completed operation files are reused. The retry flag permits unfinished workers to run again. Without it, previous failed or interrupted attempts remain recorded and are skipped. Source code, phase plans, scientific settings and source-file content must match. Downtime between invocations is excluded from the cumulative budget. While running, elapsed time is checkpointed regularly.

## Analytics storage

The benchmark retains measurements and reproducibility metadata instead of writing full data/tree snapshots. Per-node slope diagnostics and occupancy arrays become exact aggregate counts and histograms. Model certification and query validation still run. Gate counts, qubits, T-counts, component totals, arithmetic checks, source hashes, sampled-data fingerprints, query workloads and error bounds remain available. Snapshot hashes identify the deterministically rebuilt models. No full snapshot is serialized just to measure the size of a JSON file. Historical saved snapshot-size metrics remain historical values, while new rows use null for unsaved JSON size.

Sampling arrays are temporary worker inputs. They are removed when the study finishes or stops and rebuilt from the verified original SOSD files, settings and seeds on resume. Their recorded hashes must match after regeneration. Original datasets remain available and are never removed by benchmark cleanup.

Compact an existing stopped study without running experiments:

```sh
./run_qnai.sh crossover --compact-saved-results runs/crossover_books_facebook_1p5m_to_4m
```

The command preserves every recorded measurement, removes regenerable snapshots and sampling arrays, replaces verbose node lists with summaries, and regenerates result tables and plots. An audit records the original file hashes and measurement signatures. A study lock prevents cleanup while a benchmark is running.

Two recognized earlier runner revisions can receive this storage-only upgrade. The upgrade requires exact unchanged hashes for the query builders, data model, primitives, counting backend and native compiler, together with pinned hashes for the reviewed new runner and layout serializer. The manifest keeps the original source hashes and associates inherited rows with their original source revision. A fresh preflight runs before the resumed study constructs more queries. Other source changes are rejected. This does not bypass ordinary resume checks or relabel old measurements as newly computed results.

Refresh tables and plots without running another experiment:

```sh
./run_qnai.sh crossover --summarize runs/crossover_books_facebook
```

Run only the quantum/counting preflight:

```sh
./run_qnai.sh crossover --preflight-only --output runs/crossover_preflight
```

The benchmark supports a finite resource comparison for this implementation. It does not prove an asymptotic advantage, universal crossover, hardware throughput or optimal partition policy.

The compact [validation audit](../results/crossover_validation/benchmark_validation.json), [small-circuit preflight](../results/crossover_validation/preflight.json), and [regression report](../results/crossover_validation/validation.xml) accompany this implementation. The smoke run covers one size and cannot establish a trend or crossover. The full sweep is left for the terminal run.
