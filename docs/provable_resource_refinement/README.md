# Provable resource-aware refinement

The opt-in policy analyzes the actual shared-stage blocker sets and derives complete gate bounds before full candidate evaluation. It preserves the existing exact/coherent query implementation, automatic precision, resource caps, selection objective, and separator fallback.

[Formal definitions and proofs](../architecture/provable_resource_refinement.md) describe the exact bucket theorem, rescaled width conditions, direct-QROM expression, complete fragment decomposition, and strict-saving certificate. [The base audit](audit.md) records the reviewed implementation and the empty-workload regression.

## Commands

Install the locked environment as described in the root README, then run:

~~~sh
./run_qnai.sh verify

./run_qnai.sh provable-study \
  --cases 1000:16 4000:16 4000:128 \
  --candidate-budget 16 \
  --proposal-limit 128 \
  --bound-analysis-limit 128 \
  --model-fit-limit 1000000 \
  --time-budget 1800 \
  --case-timeout 240 \
  --max-rss-gb 4 \
  --output runs/provable_resource_pilot
~~~

The defaults use native Books uint32 and Facebook uint64, source-position uint32 payloads, source/query seeds 42/43, 64 point and 64 inclusive range queries, baseline leaf capacity 16, automatic precision requested at zero, and epsilon 1e-10. Supply --books and --facebook if the original verified sources are stored elsewhere. The runner does not download data.

The runner first checks expanded/native parity and coherent cleanup, then uses the packaged real samples. It next visits the listed pilot cases in order, covering both datasets at each case before proceeding. Available full source files are freshly checksum-verified, and the packaged sample keys are checked at their original source ordinals. If full sources are absent, the versioned packaged samples still run and larger cases are marked unavailable.

Every group compares the balanced separator, diverse policy, provable policy, and a separator-only adaptive control. Diverse and provable retain the same initial structural seeds where available and identical effective proposal, fitting, and full-evaluation allowances. Finite separator-only search exhaustion is reported using its actual evaluation count. Controls that remove selected models preserve topology and are outside the search budget.

To resume, repeat the scientific settings and replace --output with --resume. Only the total wall-time allowance may increase without changing the study identity. Sources and runtime must remain identical. Completed cases and eligible frozen operation profiles are reused. Prior worker attempts remain recorded. Incomplete matched groups cannot support favorable comparisons.

~~~sh
./run_qnai.sh provable-study \
  --cases 1000:16 4000:16 4000:128 \
  --candidate-budget 16 \
  --proposal-limit 128 \
  --bound-analysis-limit 128 \
  --model-fit-limit 1000000 \
  --time-budget 1800 \
  --case-timeout 240 \
  --max-rss-gb 4 \
  --resume runs/provable_resource_pilot
~~~

For a separate worktree sharing another checkout's locked environment, set QNAI_PYTHON to that environment's Python before invoking run_qnai.sh. PYTHONPATH remains bound to the current worktree.

## Other active entry points

The crossover command accepts --adaptive-search provable, also spelled --search-policy provable. Its existing default remains diverse.

~~~sh
./run_qnai.sh crossover \
  --datasets books facebook --sizes 1000 \
  --fanouts 16 --leaf-capacity 16 \
  --search-policy provable --adaptive-candidates 16 \
  --time-budget 600 --case-timeout 240 \
  --output runs/provable_crossover_1k
~~~

Builder-study accepts --builders diverse provable. It remains the older unguarded comparison runner unless an external guard is used. Use provable-study for the bounded pilot.

The Python selection API is qnai.adaptive_build.select_snapshot with search_policy="provable". Optional controls are proposal_limit, bound_analysis_limit, lookahead, exploration_interval, and learned_allowed. The last control is used for the explicitly labeled separator-only arm. The default gate objective remains one point plus one range call, with peak qubits and canonical identity breaking ties.

## Certificates and resource scope

ResourceModel in qnai/resource_bounds.py returns integer-valued gate intervals. For the proved direct/raw/binary/path/compact configuration, independent integer-stage fragments plus two fixed nonexecuting interface shells give exact gate and combined T counts. No complete candidate point/range circuit is constructed for prediction. Unchanged fragments are cached with complete stage and compiler identities.

The public stage API in qnai/resource_refinement.py includes all contributing nodes, actual promoted terminal frontiers, correction bounds, target blockers, transformation diagnostics, and post-rescaling arithmetic widths. It does not filter blockers to learned or splittable leaves.

The policy records parent/reference identity, old targets, actual recomputed frontiers, actions, bounds, guaranteed saving, certificate status, analysis overhead, full counts, actual savings, and feasibility. Certificates schedule work but cannot accept a layout. The full evaluator verifies every selected candidate and fails loudly if a bound excludes the actual count.

Peak-qubit upper bounds remain unknown. Gate improvement therefore does not prove feasibility, lower qubits, Pareto superiority, latency, or hardware speedup. Unsupported kernels retain their exact evaluator and receive unknown bounds. An equal gate bound is not used to prune a possible qubit tie improvement.

The worker's runtime and RSS guards are separate from its finite proposal, fit, analysis and full-evaluation budgets. All arms use the same guards. A profile-cache hit still consumes a candidate-evaluation slot. Measured construction prefixes are exploratory because shared-cache reuse and execution order can affect host timings.

## Saved evidence

The study writes checksummed manifests, source/runtime identities, worker outcomes, resumable candidate checkpoints, all proposal/certificate records, per-operation resources and component counts, selected stage ledgers, fixed-topology controls, Pareto comparisons, and post-hoc equal-qubit-cap catalog comparisons. Exact large-circuit depth and hardware throughput are explicitly unmeasured.

The completed [pilot results](results.md), [research decision](decision.md), and [three-perspective self-review](review.md) report both improvements and negative findings. The [worked certificate](evidence/pilot/worked_certificate.json) uses actual decoder statistics and full independent validation. [Provenance](evidence/pilot/provenance.json), [ratios](evidence/pilot/ratios.csv), [operation metrics](evidence/pilot/operation_metrics.json), and [test commands](evidence/verification.json) are committed. Full local worker/checkpoint files remain under runs and are not committed. Mathematical constructed fixtures are unit tests, not performance evidence.

The final pilot used runs/provable_resource_pilot_v2. Its experimental source is frozen at cfcfe9fca99d8b579f3aac135063a67a04720f65. Later commits add evidence, exporter and tests. To regenerate the compact evidence from a completed local run:

~~~sh
PYTHONPATH=. .venv/bin/python -m scripts.analyze_provable_study \
  runs/provable_resource_pilot_v2 \
  --output docs/provable_resource_refinement/evidence/pilot
~~~

The exporter rejects running studies, mixed sources, corrupted checksums and conflicting output provenance. It independently reconciles every evaluated predicted native/logical/T interval, native operation histogram, public-qubit lower bound, and strict parent saving against complete checkpoints. The three compressed JSONL archives retain complete candidate audits, actual per-operation candidate metrics, stage ledgers and selected-case metadata. Repeated 64-character identities use lossless {"$id": index} references into identifiers.jsonl.gz. Restore ordinary JSON rows with the exported helper:

~~~python
import gzip
import json
from pathlib import Path
from scripts.analyze_provable_study import restore_rows

folder = Path("docs/provable_resource_refinement/evidence/pilot")
identifiers = json.loads(gzip.decompress(
    (folder / "identifiers.jsonl.gz").read_bytes()))["identifiers"]
encoded = [json.loads(line) for line in gzip.decompress(
    (folder / "candidate_audit.jsonl.gz").read_bytes()).splitlines()]
proposals = restore_rows(encoded, identifiers)
~~~

Selected stage references in case_details resolve through their context and stage identifiers in stage_ledgers. These selected fragments are post-selection audits for comparator arms. Only proposal rows that explicitly precede full evaluation count toward pre-evaluation prediction coverage. The exporter checks lossless round trips before writing the archives, and provenance binds every evidence file's SHA256.
