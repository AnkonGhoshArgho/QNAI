from dataclasses import replace

from qnli_v3.model import fit_predictor,plateau_points
from .bucket_fit import fit_bucket
from .final_model import FinalPredictor,owned_bounds


def fit_node(node,records,guard,coordinate,target_rounds,*,method='bucket',trial_limit=48,pair_limit=65536,candidate_limit=4):
    if coordinate not in ('absolute','local') or method not in ('bucket','regression'):
        raise ValueError('Unknown final fitter mode')
    bound=owned_bounds(node,records,guard)
    if not bound['active'] or bound['width']==0:
        return dict(status='NO_LEARNED_DOMAIN',candidates=[],trials=0,pairs=0)
    domain=bound['domain']
    base=domain[0] if coordinate=='local' else 0
    table=tuple(key-base for key in node.table)
    translated=tuple(t-base for t in domain)
    width=max(1,(domain[1]-domain[0]).bit_length()) if coordinate=='local' else records.key_width
    if method=='bucket':
        result=fit_bucket(table,translated,width,target_rounds,trial_limit=trial_limit,pair_limit=pair_limit,candidate_limit=candidate_limit)
    else:
        model=fit_predictor(table,translated,0,precision_policy='auto')
        result=dict(status='REGRESSION_PROPOSAL',candidates=[model],trials=1,pairs=0)
    certified=[]
    for predictor in result['candidates']:
        model=FinalPredictor(coordinate,base,predictor)
        if model.certify(node.table,domain) and min(bound['width'],predictor.e_high-predictor.e_low)<=(1 << target_rounds)-1:
            certified.append(model)
    return dict(result,candidates=certified,coordinate=coordinate,base=base,effective_domain=domain,
                status='CERTIFIED_MODELS' if certified else 'NO_MODEL_WITHIN_BOUNDED_SEARCH')


def fit_frontier(snapshot,depth,target_rounds,coordinate,*,method='bucket',trial_limit=48,candidate_limit=4,fit_limit=1000000):
    replacements=dict(snapshot.models)
    trials=pairs=nodes=0
    statuses={}
    for _,node in snapshot.frontier(depth):
        if depth!=snapshot.height and node.is_leaf:
            continue
        bound=owned_bounds(node,snapshot.records,snapshot.guard)
        if not bound['active'] or bound['width']<=1:
            replacements.pop(node.prefix,None)
            continue
        if trials+trial_limit>fit_limit:
            return None,dict(status='FIT_LIMIT',trials=trials,pairs=pairs,nodes=nodes,statuses=statuses)
        result=fit_node(node,snapshot.records,snapshot.guard,coordinate,target_rounds,method=method,
                        trial_limit=trial_limit,candidate_limit=candidate_limit)
        trials+=result['trials']
        pairs+=result['pairs']
        nodes+=1
        statuses[result['status']]=statuses.get(result['status'],0)+1
        if result['candidates']:
            replacements[node.prefix]=result['candidates'][0]
        else:
            replacements.pop(node.prefix,None)
    if not replacements:
        return None,dict(status='NO_VARYING_LEARNED_MODELS',trials=trials,pairs=pairs,nodes=nodes,statuses=statuses)
    return replace(snapshot,models=tuple(replacements.items())),dict(status='CERTIFIED_COHORT',trials=trials,pairs=pairs,nodes=nodes,statuses=statuses)
