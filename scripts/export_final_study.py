import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

from qnai.crossover import source_hashes
from qnai.final_model import FinalSnapshot
from qnai.final_resources import FORMAT
from qnai.final_search import read_json,write_json
from qnai.final_study import complete,summarize
from qnai.profile_cache import circuit_runtime
from analyze_provable_study import compact_rows,compressed_rows
from final_evidence_codec import pack_snapshot,pack_raw_snapshot,unpack_snapshot,pack_stage


def export(study,output):
    study,output=Path(study).resolve(),Path(output).resolve()
    manifest=read_json(study/'manifest.json')
    if manifest['sources']!=source_hashes() or manifest['runtime']!=circuit_runtime():
        raise ValueError('Exporter requires frozen source/runtime context')
    output.mkdir(parents=True,exist_ok=True)
    report=summarize(study)
    details,candidates,stages,snapshots,attempts=[],[],{}, {},[]
    record_registry,tree_registry,catalog_registry,table_registry={},{},{},{}
    total=Counter()
    hashes={}
    for path in sorted(study.rglob('*')):
        if path.is_file() and path.suffix!='.tmp':
            hashes[str(path.relative_to(study))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for folder in sorted((study/'cases').glob('*/*/*/*')):
        if not folder.is_dir():
            continue
        label=str(folder.relative_to(study))
        result=complete(folder)
        status=read_json(folder/'worker_status.json') if (folder/'worker_status.json').exists() else dict(status='NOT_RUN')
        for path in sorted(folder.glob('attempt_*.json')):
            attempts.append(dict(case=label,attempt=path.name,**read_json(path)))
        if result is not None:
            if result['source_identity']!=hashlib.sha256(json.dumps(manifest['sources'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest():
                raise ValueError('Mixed experimental source identities')
            if result.get('snapshot'):
                packed=pack_raw_snapshot(result['snapshot'],record_registry,tree_registry)
                identity=packed['candidate_id']
                snapshots[identity]=packed
                result=dict(result,snapshot={'$snapshot':identity})
            details.append(dict(case=label,worker_status=status,result=result))
            total['complete_workers']+=1
        else:
            details.append(dict(case=label,worker_status=status,result=None))
            total['incomplete_workers']+=1
        audit_path=folder/'search/audit.json.gz'
        if not audit_path.exists():
            continue
        audit=read_json(audit_path)
        if (result is not None and 'resource_model' in result and
                audit['context']['resource_context']!=result['resource_model'].get('context_id')):
            raise ValueError('Candidate audit resource context mismatch')
        for row in audit['rows']:
            item=dict(case=label,worker_complete=result is not None,**row)
            bound=row.get('pre_full_certificate')
            if bound is not None:
                if bound['format']!=FORMAT:
                    raise ValueError('Legacy resource certificate in new evidence')
                total['analyzed_predictions']+=1
                if row.get('evaluation_status')=='COMPLETE_CIRCUIT_COSTED':
                    for name,predicted in bound['operations'].items():
                        actual=row['operations'][name]
                        for field in ['native_gates','logical_gates','t_count','peak_qubits','peak_live_qubits']:
                            if predicted[field]!={'lower':actual[field],'upper':actual[field]}:
                                raise AssertionError('False exported final resource bound')
                        for field in ['native_operations','logical_operations']:
                            if Counter(predicted[field])!=Counter(actual[field]):
                                raise AssertionError('False exported final histogram')
                        if sum(predicted['components'].values())!=actual['native_gates']:
                            raise AssertionError('Incomplete exported final ledger')
                    total['checked_predictions']+=1
                else:
                    total['unevaluated_predictions']+=1
            total['candidate_'+row['status']]+=1
            candidates.append(item)
        for path in (folder/'search/stages').glob('*.json.gz'):
            stage=read_json(path)
            key=stage['stage_id']
            if key in stages:
                for field in ['native_gates','logical_gates','native_operations','logical_operations','allocation_events']:
                    if stages[key][field]!=stage[field]:
                        raise AssertionError('Physical stage identity has conflicting exact resources')
            else:
                stages[key]=pack_stage(stage,catalog_registry,table_registry)
        for path in (folder/'search/snapshots').glob('*.json.gz'):
            raw=read_json(path)
            packed=pack_raw_snapshot(raw,record_registry,tree_registry)
            snapshots.setdefault(packed['candidate_id'],packed)
    for packed in sorted(snapshots.values(),key=lambda row:row['tree_ref']):
        unpack_snapshot(packed,record_registry,tree_registry)
    identifiers={}
    for name,rows in [('case_details',details),('candidate_audit',candidates),('stage_ledgers',list(stages.values())),
                      ('snapshots',[dict(candidate_id=k,snapshot=v) for k,v in sorted(snapshots.items())]),('attempts',attempts),
                      ('records_registry',[dict(id=k,value=v) for k,v in sorted(record_registry.items())]),
                      ('trees_registry',[dict(id=k,value=v) for k,v in sorted(tree_registry.items())]),
                      ('catalogs_registry',[dict(id=k,value=v) for k,v in sorted(catalog_registry.items())]),
                      ('tables_registry',[dict(id=k,value=v) for k,v in sorted(table_registry.items())])]:
        compressed_rows(output/(name+'.jsonl.gz'),compact_rows(rows,identifiers))
    write_json(output/'identifiers.json.gz',list(identifiers))
    write_json(output/'summary.json',report)
    settings=manifest['settings']
    schedule=[]
    datasets=settings['datasets']
    for dataset in datasets:
        schedule.append((dataset,8,16,'preflight',('E0','E+','L+')))
        for mode in ['wide','strict','plus25','plus10']:
            schedule.append((dataset,4000,128,mode,('E0','E+','L+')))
        schedule.append((dataset,4000,128,'wide',('A1','L-abs','Flat')))
        schedule.append((dataset,1000,16,'wide',('E0','E+','L+','A1')))
        for n in settings['sizes']:
            for mode in ['wide','strict']:
                schedule.append((dataset,n,128,mode,('E0','E+','L+')))
    if datasets:
        schedule.append((datasets[0],1000,16,'wide_cold_repeat',('E0','E+','L+')))
    coverage={}
    campaign=read_json(study/'campaign.json')
    for dataset,n,fanout,mode,arms in schedule:
        for arm in arms:
            label=f'cases/{dataset}/{n}_{fanout}/{mode}/{arm}'
            if label in coverage:
                continue
            folder=study/label
            finished=complete(folder)
            if finished is not None:
                state=finished['status']
            elif (folder/'worker_status.json').exists():
                state=read_json(folder/'worker_status.json')['status']
            else:
                state='NOT_RUN_'+campaign['status']
            coverage[label]=dict(case=label,dataset=dataset,records=n,fanout=fanout,cap_mode=mode,arm=arm,status=state)
    for item in details:
        if item['case'] not in coverage:
            result=item['result']
            coverage[item['case']]=dict(case=item['case'],status=item['worker_status']['status'] if result is None else result['status'],scope='Supplementary attempted diagnostic')
    write_json(output/'coverage.json',dict(rows=list(coverage.values()),scope='Predeclared mandatory/scaling arms and supplementary diagnostics; missing arms have no resource result'))
    if report['rows']:
        with (output/'ratios.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(report['rows'][0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(report['rows'])
    for name in ['manifest.json','campaign.json','sources.json','q_reference.json']:
        if (study/name).exists():
            (output/name).write_bytes((study/name).read_bytes())
    total['false_bounds']=0
    total['unique_stages']=len(stages)
    total['frozen_snapshots']=len(snapshots)
    write_json(output/'provenance.json',dict(format='qnai.final_evidence_export.v2',totals=dict(total),study_manifest=manifest,
        artifact_hashes=hashes,exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(__file__).with_name('analyze_provable_study.py').read_bytes()).hexdigest(),
        cumulative_attempt_seconds=sum(row['elapsed_seconds'] for row in attempts),
        codec_sha256=hashlib.sha256(Path(__file__).with_name('final_evidence_codec.py').read_bytes()).hexdigest(),
        decoding='Use analyze_provable_study.restore_rows, then final_evidence_codec unpack_snapshot/unpack_stage with exported registries; exact models restored without refitting',
        scope='All latest audits including incomplete workers. Full-count validation scope is checked_predictions, not unevaluated predictions.'))
    print(json.dumps(dict(total),sort_keys=True))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    export(args.study,args.output)
