from bisect import bisect_left,bisect_right

from .final_model import owned_bounds


def rank(snapshot,t):
    records=snapshot.records
    limit=1 << records.key_width
    if t>=limit:
        return records.n if t==limit else 0
    if snapshot.guard=='extreme' and records.n:
        if t<=records.keys[0]:
            return 0
        if t>records.keys[-1]:
            return records.n
    node=snapshot.root
    while True:
        bound=owned_bounds(node,records,snapshot.guard)
        if not bound['active'] or not bound['domain'][0]<=t<=bound['domain'][1]:
            raise AssertionError('Public query escaped certified active ownership')
        low,high=bound['rank_low'],bound['rank_high']
        model=snapshot.model(node)
        if model is not None:
            prediction=model.predict(t)
            clamp=lambda x:max(low,min(high,x))
            low,high=clamp(prediction+model.predictor.e_low),clamp(prediction+model.predictor.e_high)
        local=bisect_left(node.table,t,low,high)
        if not node.children:
            return node.start+local
        node=node.children[local]


def validate_workload(snapshot,workload):
    points=workload.get('point',workload.get('points'))
    ranges=workload.get('range',workload.get('ranges'))
    if points is None or ranges is None:
        raise ValueError('Unknown frozen workload shape')
    for query in points:
        value=query if isinstance(query,int) else query.get('key',query.get('query'))
        if rank(snapshot,value)!=bisect_left(snapshot.records.keys,value):
            raise AssertionError('Final point rank differs from independent reference')
    for query in ranges:
        if isinstance(query,dict):
            lo,hi=query['lower'],query['upper']
        else:
            lo,hi=query
        if rank(snapshot,lo)!=bisect_left(snapshot.records.keys,lo) or rank(snapshot,hi+1)!=bisect_right(snapshot.records.keys,hi):
            raise AssertionError('Final range boundary differs from independent reference')
    return dict(status='PASS',point_queries=len(points),range_queries=len(ranges),
                scope='Exact integer final predictor, correction and boundary reference; not large quantum state simulation')
