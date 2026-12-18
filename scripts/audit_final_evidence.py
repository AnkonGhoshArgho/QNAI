import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from analyze_provable_study import restore_rows
from final_evidence_codec import unpack_snapshot,unpack_stage
from qnai.crossover import make_workload,source_hashes
from qnai.final_kernel import stage_plan
from qnai.final_model import digest
from qnai.final_search import read_json,write_json
from qnai.profile_cache import circuit_runtime
from qnli_v3.memory import prepare_qrom


def audit(evidence,output):
    evidence=Path(evidence)
    provenance=read_json(evidence/'provenance.json')
    manifest=read_json(evidence/'manifest.json')
    assert manifest['sources']==source_hashes()
    assert manifest['runtime']==circuit_runtime()
    identifiers=read_json(evidence/'identifiers.json.gz')
    def rows(name):
        raw=[json.loads(line) for line in gzip.decompress((evidence/(name+'.jsonl.gz')).read_bytes()).splitlines()]
        return restore_rows(raw,identifiers)
    registry=lambda name:{row['id']:row['value'] for row in rows(name+'_registry')}
    records,trees,catalogs,tables=[registry(name) for name in ['records','trees','catalogs','tables']]
    snapshots={}
    for row in sorted(rows('snapshots'),key=lambda row:row['snapshot']['tree_ref']):
        frozen=unpack_snapshot(row['snapshot'],records,trees)
        assert row['snapshot']['candidate_id']==row['candidate_id']
        snapshots[frozen.circuit_id]=frozen
    stages={}
    for packed in rows('stage_ledgers'):
        stage=unpack_stage(packed,catalogs,tables)
        plan=stage['plan']
        physical={key:value for key,value in plan.items() if key not in ['stage_id','frontier','scope','numerator_all_patterns_bound']}
        assert digest(physical)==stage['stage_id']
        for catalog in plan['catalogs'].values():
            table=prepare_qrom(catalog['rows'])
            assert table.metadata(catalog['address_bits'],catalog['word_bits'],1,'direct')['table_id']==catalog['table_id']
        assert sum(stage['components'].values())==stage['native_gates']
        stages[stage['stage_id']]=stage
    candidates=rows('candidate_audit')
    checked=analyzed=unevaluated=0
    planned={}
    for row in candidates:
        bounds=row.get('pre_full_certificate')
        if bounds is None:
            continue
        analyzed+=1
        snapshot=snapshots[row['candidate_id']]
        if row['candidate_id'] not in planned:
            planned[row['candidate_id']]=[stage_plan(snapshot,depth)['stage_id'] for depth in range(snapshot.height+1)]
        assert planned[row['candidate_id']]==bounds['stage_ids']
        assert all(identity in stages for identity in bounds['stage_ids'])
        if row.get('evaluation_status')=='COMPLETE_CIRCUIT_COSTED':
            checked+=1
            for name,predicted in bounds['operations'].items():
                actual=row['operations'][name]
                for field in ['native_gates','logical_gates','t_count','peak_qubits','peak_live_qubits']:
                    assert predicted[field]==dict(lower=actual[field],upper=actual[field])
                for field in ['native_operations','logical_operations']:
                    assert Counter(predicted[field])==Counter(actual[field])
                assert sum(predicted['components'].values())==actual['native_gates']
        else:
            unevaluated+=1
    reports=[row['result'] for row in rows('case_details') if row['result'] is not None]
    grouped={}
    for report in reports:
        key=report['dataset'],report['records'],report['fanout'],report['cap_mode']
        grouped.setdefault(key,{})[report['arm']]=report
        selected=report['selected']
        if selected is None:
            continue
        snapshot=snapshots[report['snapshot']['$snapshot']]
        assert snapshot.records.key_width==report['key_width']
        assert snapshot.records.payload_width==32
        trace=make_workload(snapshot.records,report['query_count'],43)
        assert trace['fingerprint']==report['workload_fingerprint']
        assert len(trace['points'])==report['query_count'] and len(trace['ranges'])==report['query_count']
        assert selected['objective_native_gates']==sum(v['native_gates'] for v in selected['operations'].values())
        assert selected['peak_qubits']==max(v['peak_qubits'] for v in selected['operations'].values())
        assert selected['peak_qubits']<=report['cap']
        for op in selected['operations'].values():
            assert op['native_gates']==sum(op['native_operations'].values())
            assert op['t_count']==op['native_operations'].get('t',0)+op['native_operations'].get('tdg',0)
            assert op['peak_live_qubits']<=op['peak_qubits']
            assert op.get('logical_state_error_bound',0)+op['synthesis_operator_error_bound']<=report['epsilon']
        if report['arm'] in ['E0','E+','L+','L-abs']:
            assert report['evaluations']<=report['context']['budget']
            assert report['proposal_count']<=report['context']['proposal_limit']
            assert report['resource_model']['analyses']<=report['context']['bound_limit']
            assert report['fit_trials']<=report['context']['fit_limit']
    complete_groups=0
    for arms in grouped.values():
        if not all(name in arms and arms[name]['status']=='COMPLETE' for name in ['E0','E+','L+']):
            continue
        complete_groups+=1
        parent=arms['E0']
        for arm in ['E+','L+']:
            assert arms[arm]['context']['parent']==parent['selected']['candidate_id']
            assert arms[arm]['parent_charged_evaluations']==parent['evaluations']
            assert arms[arm]['cap']==parent['cap']
        assert arms['E+']['context']['budget']==arms['L+']['context']['budget']
    assert checked==provenance['totals']['checked_predictions']
    assert analyzed==provenance['totals']['analyzed_predictions']
    assert unevaluated==provenance['totals']['unevaluated_predictions']
    summary=read_json(evidence/'summary.json')
    for row in summary['comparisons']:
        arms=grouped[(row['dataset'],row['records'],row['fanout'],row['cap_mode'])]
        assert all(name in arms and arms[name]['status']=='COMPLETE' for name in ['E0','E+','L+'])
        exact,learned=arms['E+']['selected'],arms['L+']['selected']
        assert row['gate_ratio']==learned['objective_native_gates']/exact['objective_native_gates']
        assert row['qubit_ratio']==learned['peak_qubits']/exact['peak_qubits']
    report=dict(status='PASS',analyzed_predictions=analyzed,checked_predictions=checked,unevaluated_predictions=unevaluated,
        false_supported_bounds=0,snapshots_rebuilt_without_refitting=len(snapshots),physical_stages_verified=len(stages),
        complete_shared_parent_groups=complete_groups,completed_workers=len(reports),
        tests='Codec, original-domain model certificates, physical identities/catalogs, complete histograms/allocations, caps, budgets, parent charges, traces, ratios and application error',
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(output,report)
    print(json.dumps(report,sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    audit(args.evidence,args.output)
