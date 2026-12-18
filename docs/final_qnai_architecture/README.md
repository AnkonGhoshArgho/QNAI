# Final QNAI architecture cycle

Branch: `research/final-qnai-architecture`, based on verified reviewed commit
`e2c8a351874029465210a2974b25fd36fe92520c`. Final campaign application source is
`b092807`; full SHA and all source/runtime hashes are in
[evidence/campaign_execution.json](evidence/campaign_execution.json).
Final documentation/export commits do not change the measured application source.
The reviewed remote base had not advanced at the initial fetch.

This version adds a separately named ownership-aware coherent rank backend:
exact constants/pivots/bounded binary search, paid extreme guards, narrow local
ranks, certified absolute/local-coordinate affine execution, canonical physical
stage plans and complete gate/allocation certificates. Legacy kernels, snapshots,
proof-source pins and historical evidence remain unchanged. Selection is finite
and resource-driven; exact fallback is always retained. No learned winner is forced.
The new API defaults to exact-only search. Existing command defaults retain their
legacy behavior for backward compatibility; the final policy is opt-in.

Read [contract.md](contract.md), [architecture.md](architecture.md),
[mathematics.md](mathematics.md), [baseline_audit.md](baseline_audit.md),
[study_plan.md](study_plan.md), [results.md](results.md), [decision.md](decision.md),
[positioning.md](positioning.md) and [review.md](review.md). The review perspectives
are sequential self-reviews, not external peer review. Resource counts describe
logical circuits, not hardware runtime, physical qubits or quantum training.

## Commands

From this repository, with Python 3.12 and its locked dependencies:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
./run_qnai.sh verify
./run_qnai.sh final-study --help
./run_qnai.sh final-study --smoke --time-budget 300 --output runs/final_smoke
```

The default source locations are sibling `qnli_v2/data/sosd/` files. Else supply
`--books /path/books_200M_uint32 --facebook /path/fb_200M_uint64`; official full-file
checksums are required. Input datasets and virtual environments are not included
in Git. The smoke command uses committed real eight-record samples, checks them
against the verified originals, and lowers search budgets; it is validation,
not a primary performance result.

The actual final campaign command was:

```sh
./run_qnai.sh final-study \
  --time-budget 5244 --case-timeout 300 --max-rss-gb 4 \
  --output runs/final_architecture_validated
```

The reduced allowance accounts for 155.53 preliminary worker seconds. A fresh
reproduction can use the documented default 5400-second allowance. To resume the
actual campaign without resetting accumulated attempted time:

```sh
./run_qnai.sh final-study \
  --time-budget 5244 --case-timeout 300 --max-rss-gb 4 \
  --resume runs/final_architecture_validated
./run_qnai.sh final-study --summarize runs/final_architecture_validated
PYTHONPATH=. .venv/bin/python scripts/export_final_study.py \
  --study runs/final_architecture_validated \
  --output docs/final_qnai_architecture/evidence/pilot
```

The published campaign stopped scaling after the completed both-dataset 32K
wide/strict block. Books 64K E0 completed and E+ was interrupted. The estimated
next matched block exceeded the remaining allowance, as recorded in
`evidence/scaling_stop.json`. Continuing a resume may produce additional results;
it does not reproduce that incomplete stopping point automatically. To reproduce
the completed scaling core on a fresh output, specify
`--sizes 1000 2000 4000 8000 16000 32000` with the same study options.

The subsequent prescribed 4K diagnostics used the remaining cumulative allowance:

```sh
PYTHONPATH=. .venv/bin/python scripts/run_final_diagnostics.py \
  --study runs/final_architecture_validated --allowance 5244
```

This frozen campaign helper performs regression, fixed-topology, model-removal
and equivalent-coordinate checks after the primary arms. Its accounting retains
prior attempts; it does not grant a new 5244 seconds. Export after these diagnostics
to include their records. The report describes their separate post-selection scope.

Keep source, settings and runtime identical when resuming. Completed profiles are
context-bound and rechecked; a retry is not called cold. Prior attempt records
and compact interrupted audits remain available. Parent E0 construction is shared
for research efficiency but charged once to each complete E+/L+ arm. Diagnostics
are separate budgets. Per-candidate full counts and pre-evaluation bounds remain
separately labeled, including certified but unevaluated predictions.

## Executable API

```python
from qnli_v3.model import Records
from qnai.final_search import FinalSearch
from qnai.final_model import FinalSnapshot
from qnai.final_kernel import build_point, build_range

records = Records([1, 3, 5, 7], [10, 20, 30, 40], 8, 8)
result = FinalSearch(records, fanout=4, leaf_capacity=16, cap=1000,
                     budget=16, output="runs/exact_api").run()
snapshot = FinalSnapshot.from_dict(result["snapshot"])
point = build_point(snapshot)
range_query = build_range(snapshot)
```

That tiny constructed example illustrates API use, not real-data performance.
`FinalSearch(..., learned=True, parent=exact_result)` enables optional mixed
refinement under its explicit additional budget. New snapshots persist actual
coefficients, coordinate semantics and topology, then revalidate without refitting.
Only the direct/raw/path/compact final kernel is supported by its certificate;
legacy alternative memory backends are not silently included.

## Validation and evidence

Baseline suite: 438 tests plus eight subtests. Final application suite: 517 tests
plus eight subtests; focused final kernel/search suite: 79 tests. Logs under
[evidence](evidence/) record commands' outcomes, native phase checks and historical
preservation. No passing test is skipped to enable the backend. The compiler uses
the unchanged exact seven-T Toffoli and inherited compact phase-correct range
preparation with certified application error. Large real-data circuits are exact
symbolic resource emissions with independent integer query references; no large
statevector execution or hardware speed result is implied.

The compact evidence export uses lossless SHA identifier interning and shared
record/tree/catalog/table registries. Read a gzip JSONL file, then call
`scripts/analyze_provable_study.py:restore_rows` with the ordered array in
`identifiers.json.gz`. `scripts/final_evidence_codec.py` restores frozen snapshots
and physical stages without refitting. Provenance hashes bind original artifacts,
exporter and helper. Candidate snapshots and stage ledgers are retained for replay.
Preliminary evidence is isolated in `evidence/preliminary/` and never pooled with
the final corrected-policy comparisons. The final decision is in `decision.md`.

Construction comparisons sum separately isolated parent and post-parent worker
times for each charged arm. This is explicitly shared-parent diagnostic timing,
not a monolithic single-process end-to-end measurement or cold OS-cache claim.

Regenerate the report tables and vector figures after exporting:

```sh
PYTHONPATH=.:scripts .venv/bin/python scripts/summarize_final_diagnostics.py \
  --study runs/final_architecture_validated \
  --output docs/final_qnai_architecture/evidence/pilot/diagnostics.json
.venv/bin/python -m pip install -r docs/final_qnai_architecture/figures/requirements.txt
PYTHONPATH=. .venv/bin/python scripts/plot_final_study.py \
  --evidence docs/final_qnai_architecture/evidence/pilot \
  --output docs/final_qnai_architecture/figures
PYTHONPATH=.:scripts .venv/bin/python scripts/write_final_results.py \
  --evidence docs/final_qnai_architecture/evidence/pilot \
  --output docs/final_qnai_architecture/results.md
PYTHONPATH=.:scripts .venv/bin/python scripts/audit_final_evidence.py \
  --evidence docs/final_qnai_architecture/evidence/pilot \
  --output docs/final_qnai_architecture/evidence/pilot/audit.json
PYTHONPATH=.:scripts .venv/bin/python scripts/write_final_decision.py \
  --evidence docs/final_qnai_architecture/evidence/pilot \
  --validation docs/final_qnai_architecture/evidence/final_checks.json \
  --output docs/final_qnai_architecture/decision.md
```

The plotting dependency is separate from the unchanged quantum compiler lock.
The figure-data artifact records plotting versions, script and input hashes.
