from bisect import bisect_left
from contextlib import contextmanager
from unittest.mock import patch

from qnli_v3 import circuits, memory, primitives as p, shared as s
from .final_model import FinalSnapshot, digest, owned_bounds


KERNEL = 'qnai.owned_local_rank.v1'


def stage_plan(snapshot, depth):
    if not isinstance(snapshot, FinalSnapshot) or not 0 <= depth <= snapshot.height:
        raise ValueError('Final stage requires a validated final snapshot and depth')
    terminal = depth == snapshot.height
    result_width = snapshot.records.q if terminal else snapshot.path_widths[depth]
    frontier = []
    models = dict(snapshot.models)
    for digits, node in snapshot.frontier(depth):
        if not terminal and node.is_leaf:
            continue
        bound = owned_bounds(node, snapshot.records, snapshot.guard)
        if not bound['active']:
            continue
        model = models.get(node.prefix)
        frontier.append(dict(prefix=list(digits), node_prefix=list(node.prefix), start=node.start,
            table=list(node.table), m=node.m, bound=bound,
            address=s._prefix_value(digits, snapshot.path_widths),
            model=None if model is None else model.to_dict()))
    active_models = [models[tuple(row['node_prefix'])] for row in frontier if row['model'] is not None]
    coordinates = {model.coordinate for model in active_models}
    if len(coordinates) > 1:
        raise ValueError('One stage uses one coordinate cohort; mixed coordinate execution is disabled')
    coordinate = next(iter(coordinates), 'absolute')
    ell = (max((max(1, (row['bound']['domain'][1]-row['bound']['domain'][0]).bit_length())
                for row in frontier if row['model'] is not None), default=1)
           if coordinate == 'local' else snapshot.records.key_width)
    fractional = max((model.predictor.f for model in active_models), default=0)
    maximum_m = max((row['m'] for row in frontier), default=0)
    qloc = max(1, maximum_m.bit_length()) if snapshot.narrow else result_width
    parameters = []
    for row in frontier:
        model = models.get(tuple(row['node_prefix']))
        a, b = row['bound']['rank_low'], row['bound']['rank_high']
        if model is None:
            A, B, low, high, base = 0, 0, a, b, 0
            delta = b-a
        else:
            raw = model.predictor
            shift = fractional-raw.f
            A, B, low, high, base = raw.A << shift, raw.B << shift, raw.e_low, raw.e_high, model.base
            delta = min(b-a, high-low)
        parameters.append((A,B,low,high,base))
        row.update(correction_bound=delta, correction_bound_kind='SOUND_CLIPPED_UPPER_BOUND' if model else 'EXACT_ENDPOINT_SPAN')
    separator_only = not active_models
    coefficient_width = max(1, max((x[0] for x in parameters), default=0).bit_length()) if active_models else 0
    numerator_bound = max((A*((1 << ell)-1)+abs(B) for A,B,_,_,_ in parameters), default=0)
    numerator_width = max(2, numerator_bound.bit_length()+1) if active_models else 0
    signed_bound = max((maximum_m+max(abs(low),abs(high)) for _,_,low,high,_ in parameters), default=0)
    error_width = max(2, signed_bound.bit_length()+1) if active_models else 0
    fields = [('A',coefficient_width),('B',numerator_width),('error_low',error_width),('error_high',error_width),
              ('maximum',qloc),('rank_low',qloc),('rank_high',qloc),
              ('span_start',snapshot.records.q if terminal else 0),
              ('base',ell if coordinate == 'local' else 0),('valid',1)]
    rows, keys, pivots = {}, {}, {}
    prefix_width = sum(snapshot.path_widths[:depth])
    maximum = max((row['correction_bound'] for row in frontier), default=0)
    pivot = separator_only and maximum <= 1 and snapshot.specialization == 'auto'
    for row, (A,B,low,high,base) in zip(frontier, parameters):
        values = [A,B,low,high,row['m'],row['bound']['rank_low'],row['bound']['rank_high'],row['start'] if terminal else 0,base,1]
        word, shift = 0, 0
        for (_, width), value in zip(fields,values):
            word |= (value % (1 << width)) << shift
            shift += width
        rows[row['address']] = word
        for index,key in enumerate(row['table']):
            keys[row['address'] | (index << prefix_width)] = key | (1 << snapshot.records.key_width)
        if row['bound']['width'] == 1:
            pivots[row['address']] = row['table'][row['bound']['rank_low']] | (1 << snapshot.records.key_width)
    catalogs = dict(descriptors=dict(rows=rows,address_bits=prefix_width,word_bits=sum(width for _,width in fields)),
                    keys=dict(rows=pivots if pivot else keys,address_bits=prefix_width if pivot else prefix_width+qloc+1,
                              word_bits=snapshot.records.key_width+1))
    for catalog in catalogs.values():
        prepared = memory.prepare_qrom(catalog['rows'])
        catalog['table_id'] = prepared.metadata(catalog['address_bits'],catalog['word_bits'],1,'direct')['table_id']
    physical = dict(kernel=KERNEL,depth=depth,terminal=terminal,key_width=snapshot.records.key_width,
                    prefix_width=prefix_width,ordered_prefix_widths=list(snapshot.path_widths[:depth]),
                    result_width=result_width,global_width=snapshot.records.q,local_rank_width=qloc,
                    coordinate=coordinate,coordinate_width=ell,fractional=fractional,fields=fields,
                    separator_only=separator_only,maximum=maximum,rounds=maximum.bit_length(),
                    specialization='pivot' if pivot else 'binary',guard=snapshot.guard,
                    catalogs=catalogs,copy_control_width=1)
    return dict(physical, stage_id=digest(physical), frontier=frontier,
                numerator_all_patterns_bound=numerator_bound,
                scope='Shared physical plan used by emission and estimation; frontier provenance is separate')


def _clamp(e, source, low, high):
    output = e.alloc(len(source))
    below, before_high = e.alloc(2)
    begin = e.mark()
    p.less_register(e, source, low, below)
    p.less_register(e, source, high, before_high)
    copied = e.mark()
    s._copy(e, low, output, [below])
    e.qc.x(below)
    s._copy(e, source, output, [below,before_high])
    e.qc.x(below)
    e.qc.x(before_high)
    s._copy(e, high, output, [before_high])
    e.qc.x(before_high)
    s._inverse(e, begin, copied)
    e.free([below,before_high])
    return output


def frontier_rank(e, snapshot, depth, threshold, prefix, result, controls=(), plan=None):
    plan = stage_plan(snapshot,depth) if plan is None else plan
    if (len(threshold),len(prefix),len(result),len(controls)) != (plan['key_width'],plan['prefix_width'],plan['result_width'],1):
        raise ValueError('Final rank interface mismatch')
    if len(set(list(threshold)+list(prefix)+list(result)+list(controls))) != len(threshold)+len(prefix)+len(result)+len(controls):
        raise ValueError('Overlapping final stage wires')
    if not plan['frontier']:
        return dict(plan=plan,all_helpers_cleaned=True)
    allocated = []
    def alloc(n):
        bits=e.alloc(n)
        allocated.extend(bits)
        return bits
    descriptor=alloc(sum(width for _,width in plan['fields']))
    fields,position={},0
    for name,width in plan['fields']:
        fields[name]=descriptor[position:position+width]
        position+=width
    q,w=plan['local_rank_width'],plan['key_width']
    low,high,answer=alloc(q),alloc(q),alloc(q)
    begin=e.mark()
    memory.load_qrom(e,prefix,descriptor,plan['catalogs']['descriptors']['rows'],'descriptors')
    if plan['separator_only']:
        s._copy(e,fields['rank_low'],low)
        s._copy(e,fields['rank_high'],high)
    else:
        coordinate=threshold
        if plan['coordinate']=='local':
            coordinate=alloc(plan['coordinate_width'])
            s._copy(e,threshold[:len(coordinate)],coordinate)
            s._subtract(e,fields['base'],coordinate)
        numerator=alloc(len(fields['B']))
        prediction=alloc(q)
        numerator_begin=e.mark()
        s._copy(e,fields['B'],numerator)
        p.multiply_accumulate(e,coordinate,fields['A'],numerator)
        numerator_end=e.mark()
        s._clip(e,numerator,plan['fractional'],fields['maximum'],prediction)
        s._inverse(e,numerator_begin,numerator_end)
        for error,target in [('error_low',low),('error_high',high)]:
            shifted=s._shifted_error_bound(e,prediction,fields[error],fields['maximum'])
            clipped=_clamp(e,shifted,fields['rank_low'],fields['rank_high'])
            allocated.extend(shifted+clipped)
            s._copy(e,clipped,target)
    probe_ranges=[]
    if plan['maximum']:
        key=alloc(w+1)
        comparison=alloc(1)[0]
        if plan['specialization']=='pivot':
            probe_begin=e.mark()
            memory.load_qrom(e,prefix,key,plan['catalogs']['keys']['rows'],'keys')
            p.less_register(e,key[:w],threshold,comparison)
            copied=e.mark()
            p.mcx(e,[key[-1],comparison],answer[0])
            s._inverse(e,probe_begin,copied)
            probe_ranges.append([probe_begin,e.mark()])
        else:
            index=alloc(q+1)
            in_window,zero=alloc(2)
            for level in reversed(range(plan['rounds'])):
                probe_begin=e.mark()
                s._copy(e,low,index)
                p.add_register(e,answer[level+1:],index[level+1:])
                p.add_const(e,index,(1 << level)-1)
                memory.load_qrom(e,list(prefix)+index,key,plan['catalogs']['keys']['rows'],'keys')
                p.less_register(e,index,high+[zero],in_window)
                p.less_register(e,key[:w],threshold,comparison)
                copied=e.mark()
                p.mcx(e,[key[-1],in_window,comparison],answer[level])
                s._inverse(e,probe_begin,copied)
                probe_ranges.append([probe_begin,e.mark()])
    p.add_register(e,low,answer)
    global_rank=alloc(len(result))
    s._copy(e,answer,global_rank)
    if plan['terminal']:
        p.add_register(e,fields['span_start'],global_rank)
    copied=e.mark()
    s._copy(e,global_rank,result,list(controls)+fields['valid'])
    s._inverse(e,begin,copied)
    e.free(allocated)
    return dict(plan=plan,probe_ranges=probe_ranges,all_helpers_cleaned=True)


def forward_rank(e,snapshot,threshold,output,path,**options):
    if options:
        raise ValueError('Final backend has fixed direct/raw/path/compact memory semantics')
    w=snapshot.records.key_width
    if (len(threshold),len(output),len(path)) != (w+1,snapshot.records.q,sum(snapshot.path_widths)):
        raise ValueError('Final widened rank interface mismatch')
    ordinary=e.alloc(1)[0]
    guard_begin=e.mark()
    flags=[]
    if snapshot.guard=='extreme' and snapshot.records.n:
        below,above=e.alloc(2)
        flags=[below,above]
        p.less_const(e,threshold[:w],snapshot.records.keys[0]+1,below)
        p.less_const(e,threshold[:w],snapshot.records.keys[-1]+1,above)
        e.qc.x(above)
        for bit in [threshold[-1],below,above]:
            e.qc.x(bit)
        p.mcx(e,[threshold[-1],below,above],ordinary)
        for bit in [threshold[-1],below,above]:
            e.qc.x(bit)
    else:
        e.qc.x(ordinary)
        e.qc.cx(threshold[-1],ordinary)
    guard_end=e.mark()
    offset=0
    stages=[]
    for depth in range(snapshot.height+1):
        destination=output if depth==snapshot.height else path[offset:offset+snapshot.path_widths[depth]]
        stages.append(frontier_rank(e,snapshot,depth,threshold[:w],path[:offset],destination,controls=[ordinary]))
        if depth<snapshot.height:
            offset+=snapshot.path_widths[depth]
    if flags:
        e.qc.x(threshold[-1])
        for j,bit in enumerate(output):
            if snapshot.records.n >> j & 1:
                p.mcx(e,[threshold[-1],flags[1]],bit)
        e.qc.x(threshold[-1])
    s._inverse(e,guard_begin,guard_end)
    e.free([ordinary]+flags)
    sentinel=e.alloc(1)[0]
    p.equal_const(e,threshold,1 << w,sentinel)
    for j,bit in enumerate(output):
        if snapshot.records.n >> j & 1:
            e.qc.cx(sentinel,bit)
    p.equal_const(e,threshold,1 << w,sentinel)
    e.free([sentinel])
    return dict(kernel=KERNEL,guard=snapshot.guard,stages=stages)


@contextmanager
def backend():
    with patch.object(circuits,'forward_rank',forward_rank):
        yield


def build_point(snapshot):
    with backend():
        return circuits.build_point(snapshot)


def build_range(snapshot,epsilon=None):
    with backend():
        return circuits.build_range(snapshot,epsilon=epsilon)


def build_rank(snapshot):
    with backend():
        return circuits.build_rank(snapshot)
