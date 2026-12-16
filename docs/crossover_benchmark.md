# Adaptive real-data crossover benchmark

This benchmark searches for observed resource trends and sustained crossover points. It does not assume that QNAI will outperform separator routing. It preserves the current quantum query architecture and the corrected automatic predictor precision.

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

The initial cumulative wall-time budget is 1,800 seconds. The scan doubles from 1,024 through 1,048,576 records, with fanouts 16 and 64 and 16 records per leaf. It alternates datasets and fanouts at each size. Each architecture has one point-query and one inclusive range-state circuit per configuration. Range output is a uniform state over matching records, with the existing empty-range contract and total state-error budget of `1e-10`.

Each worker has a five-minute timeout and an 8 GiB RSS ceiling. There is no default native-gate ceiling. Exact symbolic totals above explicitly configured qubit/gate ceilings remain in the results and carry an over-limit status. A resource-limited configuration is not presented as feasible.

## Matching and sampling

The source files must match the official SOSD sizes, headers and checksums. Values retain their native 32-bit Books or 64-bit Facebook representation. Payloads are original source ordinals in 32 bits. No key normalization, hand-selected key interval, synthetic dataset or rescaling is introduced.

A seeded sampling-without-replacement stream generates source ordinals. The first N ordinals define the N-record subset. Sorting those ordinals preserves source order. Every larger subset contains its smaller predecessors. This stream is prefix-stable even if its requested maximum length changes. Pool hashes are saved and verified on resume.

Both architectures use identical balanced node partitions, fanout, leaf capacity, direct coherent QROM, binary correction, path traversal, payloads and query interfaces. A topology fingerprint excludes model coefficients and verifies equal spans, separator tables and owned intervals. A mismatch prevents computing a resource ratio. Learned models appear at the same nodes used by the current implementation, including leaves. No candidate search selects a favorable architecture or precision. Automatic precision prevents positive-slope underflow. `--precision` supplies only its minimum precision.

Training is the existing deterministic exact-rational classical fit derived from the reversible predictor equation. It runs once per snapshot and its duration is reported separately. It is excluded from quantum query gate counts. A resumed incomplete worker rebuilds the same snapshot before continuing. This setup does not claim quantum training.

## Resource counting and validation

The count-only backend runs the existing circuit builders in a separate process. It records compressed representations of multi-controlled X gates, constant additions and sparse QROM. These representations summarize exactly the gates emitted by the current implementation. They do not replace the query algorithm or reduce its gate count. Allocation follows the existing allocator. Repeated inverse sections preserve their original gate order.

Native accounting uses the same seven-T exact Toffoli template and the same paired Clifford+T rotation synthesis and error allowance as `native_compile`. No cancellation or hardware mapping is introduced. The preflight compares native gate histograms, logical gate counts, qubits, T-count, native depth and T-depth against actual small Qiskit circuits for both architectures and both query types. Additional tests compare the full logical gate sequence for the compressed primitives and point circuits.

For k controls, the existing clean-work multi-controlled X emits `2k - 3` Toffolis and uses `k - 2` temporary wires when k is at least three. Constant addition sums these chain costs over the same set bits and target positions as the original emitter. Sparse QROM counts the same trie edges and data-word one bits. Each zero-selector edge contributes four X gates. Each first-level edge contributes two controlled-NOT gates, and each deeper edge contributes two Toffolis. A data-word one bit contributes a controlled-NOT, or X when there are no address wires. Inverse sections reverse the original logical sequence. These identities are checked against emitted gates.

Preflight also checks the 64-bit positive-slope repair. Small complex query superpositions check relative phases, arbitrary point-output XOR, external-reference correlations, empty and reversed ranges, duplicates, and private-wire cleanup. Point circuits also undergo native complex-state evolution. Range logical evolution and native synthesis error certificates are checked. Full native evolution of large range circuits is not claimed.

At every real-data size, every model certificate and plateau endpoint is checked against integer rank. Whole-query references cover present and absent keys, duplicate and domain boundaries, full, singleton, reversed and variable-selectivity ranges. Sizes up to 4,096 additionally check every key and its neighboring thresholds. Larger whole-query checks are sampled. Signed numerator bounds cover the entire native input domain. Certificates establish exact rank correction independently of whether a predictor is useful.

Gate counts, T-counts, qubits and component totals are exact for this compiler policy. Depth requires streaming the native gate schedule. By default, this additional work is performed only for circuits with at most 2,000,000 logical gates. Above that ceiling, depth and T-depth are null with an explicit status and safe bounds. Primary gate, T-count and qubit totals remain complete. Use `--depth-work-limit 0` to request exact depths without that ceiling, subject to the time and RSS budgets. Missing depths do not become zero or estimated measurements.

Component totals partition native gates into QROM, prediction, correction/rank, range preparation and other interface/arithmetic work. The correction/rank category also includes shared routing bookkeeping. Adjoint replay is a separate overlapping diagnostic, including inverse arithmetic. It must not be added again to component totals. QROM forward count-emission/catalog-accounting time and total symbolic accounting time are classical construction costs. They are not physical query latency or throughput. Throughput remains explicitly unmeasured.

## Thresholds

Every ratio is learned cost divided by separator cost. Positive trends require two consecutive dataset doublings with an absolute ratio decrease of at least 0.01 at each step. The report also retains unfiltered decreases. A gate crossover requires a ratio below one at N and at 2N. Its bracket is the preceding completed doubling at or above one through N, when available. A crossover already present at the smallest tested size has no observed left bracket. Missing comparisons break confirmation chains. No monotonicity beyond the observed sequence is assumed.

Point and range thresholds are independent. A dataset/fanout series stops growing after both have a confirmed native-gate crossover. The time and resource budgets can stop evaluation earlier. Unrun, failed and over-limit configurations remain visible. Gate savings accompanied by increased qubits are explicitly marked as a trade-off.

`--confirm-subset` repeats important gate crossover sizes with the independent seed `sample_seed + 1`, if budget remains. It does not turn a single dataset into independent population evidence. Intermediate bracket refinement is not automatic. The doubling bracket remains explicit.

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
- `cases/...`: frozen snapshots, reference workloads, correctness reports, arithmetic widths, correction bounds, compiled probe rounds and memory catalogs.

The script prints progress when each architecture starts. Completed operation totals appear in `workers.log`. Another terminal can inspect progress with `tail -f runs/crossover_books_facebook/workers.log`.

Resume with the same scientific settings. Increase the cumulative time budget explicitly when more time is wanted:

```sh
./run_qnai.sh crossover --resume runs/crossover_books_facebook --time-budget 3600 --retry-incomplete
```

Completed operation files are reused. The retry flag permits unfinished workers to run again. Without it, previous failed or interrupted attempts remain recorded and are skipped. Source code, phase plans, scientific settings and source-file content must match. Downtime between invocations is excluded from the cumulative budget. While running, elapsed time is checkpointed regularly.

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
