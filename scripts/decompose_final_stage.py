from unittest.mock import patch

from qnai import final_kernel as k
from qnai.counting import counting_backend
from qnai.resource_bounds import native_integer_counts
from qnli_v3 import primitives as p,shared as s
from qnli_v3.primitives import Emitter


def cost(widths,function):
    with counting_backend():
        e=Emitter()
        registers=[e.alloc(width) for width in widths]
        function(e,*registers)
    return native_integer_counts(e.qc.count_ops()).total()


def decompose(ledger):
    plan=ledger['plan']
    if not plan['frontier']:
        return dict(total=0,validated=True)
    fields=dict(plan['fields'])
    q,g=plan['local_rank_width'],plan['result_width']
    result={}
    result['descriptor_qrom']=ledger['components'].get('descriptors_qrom',0)
    result['base_copy_subtract_and_inverse']=0
    result['numerator_compute_cleanup']=0
    result['prediction_clip_and_inverse']=0
    result['error_and_ownership_clamps_and_inverse']=0
    result['exact_endpoint_copies']=0
    if plan['separator_only']:
        result['exact_endpoint_copies']=4*q
    else:
        if plan['coordinate']=='local':
            ell=plan['coordinate_width']
            def coordinate(e,threshold,base,x):
                s._copy(e,threshold,x)
                s._subtract(e,base,x)
            result['base_copy_subtract_and_inverse']=2*cost([ell,ell,ell],coordinate)
        def numerator(e,x,a,b,n):
            s._copy(e,b,n)
            p.multiply_accumulate(e,x,a,n)
        result['numerator_compute_cleanup']=4*cost([plan['coordinate_width'],fields['A'],fields['B'],fields['B']],numerator)
        result['prediction_clip_and_inverse']=2*cost([fields['B'],q,q],lambda e,n,m,target:s._clip(e,n,plan['fractional'],m,target))
        def bound(e,prediction,error,maximum,low,high,target):
            shifted=s._shifted_error_bound(e,prediction,error,maximum)
            clipped=k._clamp(e,shifted,low,high)
            s._copy(e,clipped,target)
        one_bound=cost([q,fields['error_low'],q,q,q,q],bound)
        result['error_and_ownership_clamps_and_inverse']=4*one_bound
    probes=sum(row['native_gates'] for row in ledger['probes'])
    result['probe_key_qrom']=ledger['components'].get('keys_qrom',0)
    result['probe_compare_address_flag_cleanup']=probes-result['probe_key_qrom']
    result['local_rank_add_and_inverse']=2*cost([q,q],lambda e,low,answer:p.add_register(e,low,answer))
    result['local_to_global_copy_and_inverse']=2*min(q,g)
    result['global_span_add_and_inverse']=2*cost([g,g],lambda e,span,answer:p.add_register(e,span,answer)) if plan['terminal'] else 0
    result['controlled_result_copy']=cost([g,g,1,1],lambda e,source,target,ordinary,valid:s._copy(e,source,target,ordinary+valid))
    total=sum(result.values())
    if total!=ledger['native_gates']:
        raise AssertionError(('Detailed stage decomposition mismatch',total,ledger['native_gates'],result))
    return dict(components=result,total=total,validated=True,stage_id=plan['stage_id'],
                scope='Post-selection integer-template decomposition; no additional full candidate query or pre-evaluation claim')


def rank_shell(snapshot):
    with counting_backend(),patch.object(k,'frontier_rank',lambda *args,**kwargs:{}):
        e=Emitter()
        threshold=e.alloc(snapshot.records.key_width+1)
        answer=e.alloc(snapshot.records.q)
        path=e.alloc(sum(snapshot.path_widths))
        k.forward_rank(e,snapshot,threshold,answer,path)
    gates=native_integer_counts(e.qc.count_ops()).total()
    return dict(forward_rank_guards_sentinel=gates,point_rank_shell_gates=2*gates,range_rank_shell_gates=4*gates,
                scope='Guards/sentinel only; complete interface shells also include records, query outputs and range preparation')
