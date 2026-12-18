# Final compact evidence

The measured application source and runtime are frozen in manifest.json and
campaign_execution.json one directory above. summary.json and ratios.csv contain
terminal matched results. coverage.json includes every scheduled missing arm.
All latest candidate audits, including the interrupted 64K worker, are retained.

The v2 export uses lossless SHA interning plus shared record/tree/catalog/table
registries. Decode each gzip JSONL stream with analyze_provable_study.restore_rows
and identifiers.json.gz. Use final_evidence_codec.unpack_snapshot with the record
and tree registries, or unpack_stage with catalog/table registries. Snapshot
reconstruction builds only exact topology and loads the original frozen models;
it never refits coefficients. The codec caches at most four rebuilt topologies.
Inputs are immutable during reconstruction. audit.json records a separate replay
of model certificates, physical identities, resource histograms, caps, budgets,
parent charges, traces, ratios and application error.

Full logical allocation traces and frontier provenance are intentionally retained
for the resource proof audit. This is metadata, not native gate lists or full SOSD
inputs. The source records remain uint32/uint64 and retain uint32 source ordinals.
Source checksums identify the verified original files. Large statevectors and
hardware execution were not performed.

candidate_audit.jsonl.gz distinguishes pre-evaluation predictions from complete
independent counts. Unevaluated predictions are not described as checked. Direct
supplementary model-removal/equivalent-coordinate evaluations are additionally in
case_details.jsonl.gz; they do not donate search results to primary E+/L+ arms.
The preliminary campaign is separate and remains charged in the total allowance.
