import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from qnai.final_kernel import stage_plan
from qnai.final_model import FinalSnapshot
from qnai.final_search import read_json,write_json
from qnai.final_study import complete
from qnli_v3.model import plateau_points
from decompose_final_stage import decompose,rank_shell


def predicted_values(model,domain):
    p=model.predictor
    left,right=(t-model.base for t in domain)
    scale=1 << p.f
    ceil=lambda value:-((-value)//p.A)
    values=[]
    for value in range(p.m+1):
        lower=left if value==0 else max(left,ceil(value*scale-p.B))
        upper=right if value==p.m else min(right,((value+1)*scale-1-p.B)//p.A)
        if lower<=upper:
            values.append(value)
    return values


def diagnostics(study,output):
    study,output=Path(study),Path(output)
    rows=[]
    for folder in sorted((study/'cases').glob('*/*/*/*')):
        report=complete(folder)
        if report is None or report.get('snapshot') is None:
            continue
        snapshot=FinalSnapshot.from_dict(report['snapshot'])
        stage_rows=[]
        shell_controls=rank_shell(snapshot)
        for depth in range(snapshot.height+1):
            plan=stage_plan(snapshot,depth)
            spans=[max(1,(row['bound']['domain'][1]-row['bound']['domain'][0]).bit_length()) for row in plan['frontier']]
            stage_rows.append(dict(depth=depth,active_rows=len(plan['frontier']),
                owned_span_bits_median=None if not spans else float(np.median(spans)),
                owned_span_bits_p95=None if not spans else float(np.percentile(spans,95)),
                owned_span_bits_max=max(spans,default=0),fields=plan['fields'],coordinate=plan['coordinate'],
                coordinate_width=plan['coordinate_width'],fractional=plan['fractional'],local_rank_width=plan['local_rank_width'],
                old_maximum=max((r['bound']['old_width'] for r in plan['frontier']),default=0),
                owned_maximum=max((r['bound']['width'] for r in plan['frontier']),default=0),achieved_bound=plan['maximum'],rounds=plan['rounds'],
                key_catalog_rows=len(plan['catalogs']['keys']['rows']),descriptor_rows=len(plan['catalogs']['descriptors']['rows']),specialization=plan['specialization']))
        leaf_audit=Counter()
        for node in snapshot.nodes:
            if node.is_leaf and node.m in (2,3,4):
                leaf_audit[f'size_{node.m}_total']+=1
                model=snapshot.model(node)
                if model is None:
                    leaf_audit[f'size_{node.m}_exact']+=1
                else:
                    points=plateau_points(node.table,(model.predictor.owned[0]+model.base,model.predictor.owned[1]+model.base))
                    domain=(model.predictor.owned[0]+model.base,model.predictor.owned[1]+model.base)
                    values=predicted_values(model,domain)
                    leaf_audit[f'size_{node.m}_reachable_prediction_values_{len(values)}']+=1
                    if len(values)<=2:
                        leaf_audit[f'size_{node.m}_threshold_like_predictor']+=1
                    leaf_audit[f'size_{node.m}_learned']+=1
                    leaf_audit[f'size_{node.m}_prediction_span_{max(values)-min(values)}']+=1
                    leaf_audit[f'size_{node.m}_error_span_{model.predictor.e_high-model.predictor.e_low}']+=1
        audit_path=folder/'search/audit.json.gz'
        best_learned={}
        counts=Counter()
        if audit_path.exists():
            audit=read_json(audit_path)
            for candidate in audit['rows']:
                counts[candidate['status']]+=1
                if candidate.get('learned_nodes',0)>0 and candidate.get('evaluation_status')=='COMPLETE_CIRCUIT_COSTED':
                    coord=candidate['details'].get('coordinate','mixed')
                    prior=best_learned.get(coord)
                    if prior is None or (candidate['objective_native_gates'],candidate['peak_qubits'])<(prior['gates'],prior['qubits']):
                        best_learned[coord]=dict(candidate_id=candidate['candidate_id'],gates=candidate['objective_native_gates'],
                            qubits=candidate['peak_qubits'],learned_nodes=candidate['learned_nodes'],status=candidate['status'],
                            height=candidate['tree_height'],bounds=candidate.get('correction_bounds'))
                        terminal_id=candidate['pre_full_certificate']['stage_ids'][-1]
                        terminal=read_json(folder/'search/stages'/(terminal_id+'.json.gz'))
                        plan=terminal['plan']
                        spans=[max(1,(r['bound']['domain'][1]-r['bound']['domain'][0]).bit_length()) for r in plan['frontier']]
                        best_learned[coord]['detailed_terminal_decomposition']=decompose(terminal)
                        best_learned[coord]['terminal_stage']=dict(fields=plan['fields'],coordinate_width=plan['coordinate_width'],
                            fractional=plan['fractional'],rounds=plan['rounds'],maximum=plan['maximum'],
                            local_rank_width=plan['local_rank_width'],native_gates=terminal['native_gates'],components=terminal['components'],
                            owned_span_bits_median=None if not spans else float(np.median(spans)),
                            owned_span_bits_p95=None if not spans else float(np.percentile(spans,95)),owned_span_bits_max=max(spans,default=0))
                        frozen=FinalSnapshot.from_dict(read_json(folder/'search/snapshots'/(candidate['candidate_id']+'.json.gz')))
                        exact_id=replace(frozen,models=()).circuit_id
                        control=next((r for r in audit['rows'] if r.get('candidate_id')==exact_id and r.get('evaluation_status')=='COMPLETE_CIRCUIT_COSTED'),None)
                        best_learned[coord]['same_topology_fixed_kernel_exact']=(None if control is None else
                            dict(candidate_id=exact_id,gates=control['objective_native_gates'],qubits=control['peak_qubits'],
                                 status=control['status'],scope='Fully evaluated exact model removal under identical topology/guard/kernel; no additional exact kernel optimization'))
                        tiny=Counter()
                        for node in frozen.nodes:
                            model=frozen.model(node)
                            if model is not None and node.is_leaf and node.m in (2,3,4):
                                domain=[t+model.base for t in model.predictor.owned]
                                values=predicted_values(model,domain)
                                tiny[f'size_{node.m}_reachable_prediction_values_{len(values)}']+=1
                                tiny[f'size_{node.m}_error_span_{model.predictor.e_high-model.predictor.e_low}']+=1
                                if len(values)<=2:
                                    tiny[f'size_{node.m}_threshold_like']+=1
                        best_learned[coord]['tiny_leaf_audit']=dict(tiny)
        rows.append(dict(case=str(folder.relative_to(study)),dataset=report['dataset'],records=report['records'],fanout=report['fanout'],
            arm=report['arm'],cap_mode=report['cap_mode'],selected_candidate=snapshot.circuit_id,selected_stages=stage_rows,rank_guard_sentinel_costs=shell_controls,
            tiny_leaf_audit=dict(leaf_audit),best_fully_evaluated_learned=best_learned,candidate_status_counts=dict(counts)))
    write_json(output,dict(rows=rows,scope='Selected stages and tiny-leaf diagnostics; best learned candidates can be nonwinning or cap-infeasible and are explicitly labeled'))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    diagnostics(args.study,args.output)
