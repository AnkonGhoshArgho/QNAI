from bisect import bisect_left
from itertools import combinations_with_replacement, product

import pytest

from qnai.final_model import FinalSnapshot, owned_bounds
from qnli_v3.model import Records, build_snapshot


@pytest.mark.parametrize("guard", ["none", "extreme"])
def test_final_ownership_exhaustive(guard):
    for n in range(6):
        for keys in combinations_with_replacement(range(4), n):
            tree = build_snapshot(Records(keys, key_width=2, payload_width=0), fanout=3, leaf_capacity=2, learned=False)
            frozen = FinalSnapshot(tree, guard=guard)
            assert FinalSnapshot.from_dict(frozen.to_dict()).to_dict() == frozen.to_dict()
            for node in tree.nodes:
                bound = owned_bounds(node, tree.records, guard)
                if bound["active"]:
                    ranks = [bisect_left(node.table, t) for t in range(bound["domain"][0], bound["domain"][1]+1)]
                    assert (min(ranks), max(ranks)) == (bound["rank_low"], bound["rank_high"])
                    if bound["width"] == 1:
                        a = bound["rank_low"]
                        assert all(bisect_left(node.table,t) == a + int(node.table[a] < t) for t in range(bound["domain"][0],bound["domain"][1]+1))


def test_final_binary_search_invariant():
    for n in range(9):
        table = tuple(2*i for i in range(n))
        for low, high in combinations_with_replacement(range(n+1), 2):
            for t in range(2*n+2):
                truth = bisect_left(table,t)
                if not low <= truth <= high:
                    continue
                answer = 0
                for level in reversed(range((high-low).bit_length())):
                    index = low + (answer >> (level+1) << (level+1)) + (1 << level)-1
                    if index < high and index < n and table[index] < t:
                        answer |= 1 << level
                assert low+answer == truth


@pytest.mark.parametrize('guard',['none','extreme'])
@pytest.mark.parametrize('specialization',['binary','auto'])
@pytest.mark.parametrize('keys',[[],[0],[2,2,2,2],[0,1,1,2,3],[0,2,4,4,6,7],[0,1,2,3,4,6,7]])
def test_final_exact_rank_and_point_circuits(guard,specialization,keys):
    from qnai.final_kernel import build_rank,build_point
    from qnli_v3.validation import pack,permutation,point_answer
    records=Records(keys,range(len(keys)),key_width=3,payload_width=3)
    tree=build_snapshot(records,fanout=3,leaf_capacity=2,learned=False)
    snapshot=FinalSnapshot(tree,guard,specialization)
    rank=build_rank(snapshot)
    for t in range(16):
        r,path=tree.rank_with_path(t)
        if guard=='extreme' and keys and (t<=keys[0] or (keys[-1]<t<8)):
            path=(0,)*tree.height
        wanted_path=sum(digit << sum(tree.path_widths[:i]) for i,digit in enumerate(path))
        for target in [0,(1 << records.q)-1]:
            source=pack(rank.registers['threshold'],t)|pack(rank.registers['rank'],target)
            expected=source^pack(rank.registers['rank'],r)^pack(rank.registers['path'],wanted_path)
            assert permutation(rank.circuit,source)==expected
    point=build_point(snapshot)
    for t,target in product(range(8),[0,(1 << len(point.registers['answer']))-1]):
        source=pack(point.registers['query'],t)|pack(point.registers['answer'],target)
        assert permutation(point.circuit,source)==source^pack(point.registers['answer'],point_answer(records,t))


def test_final_guard_coherent_range_and_phases():
    import math
    from qnai.final_kernel import build_range
    from qnli_v3.validation import pack,sparse_evolve,state_error,ideal_range
    tree=build_snapshot(Records([1,2,2,3],[5,2,7,1],key_width=2,payload_width=3),fanout=3,leaf_capacity=2,learned=False)
    query=build_range(FinalSnapshot(tree,'extreme'))
    pairs=[(0,3),(2,2),(3,1),(0,0),(3,3)]
    initial,expected={},{}
    for j,(lo,hi) in enumerate(pairs):
        amplitude=complex(0,1)**j/math.sqrt(len(pairs))
        source=pack(query.registers['lower'],lo)|pack(query.registers['upper'],hi)
        initial[source]=amplitude
        for address,value in ideal_range(query,tree,lo,hi).items():
            expected[address]=amplitude*value
    actual=sparse_evolve(query.circuit,initial,timeout=60)
    assert state_error(actual,expected)<tree.config.epsilon


@pytest.mark.parametrize('guard,specialization,narrow',list(product(['none','extreme'],['auto','binary'],[False,True])))
def test_final_resource_expanded_parity(guard,specialization,narrow):
    from qnai.final_kernel import build_point,build_range
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnai.counting import counting_backend,count_resources
    from qnli_v3.resources import native_compile
    tree=build_snapshot(Records([0,1,1,3,6,7],key_width=3,payload_width=3),fanout=3,leaf_capacity=2,learned=False)
    snapshot=FinalSnapshot(tree,guard,specialization,narrow)
    model=FinalResourceModel(tree.records,tree.config.epsilon)
    bounds=model.analyze(snapshot)
    actual=full_evaluate(snapshot)
    model.validate(bounds,actual)
    point=build_point(snapshot)
    _,expanded=native_compile(point.circuit,max_gates=None,max_logical_gates=None)
    for key in ['native_gates','logical_gates','t_count','peak_qubits','native_operations','logical_operations']:
        assert expanded[key]==actual['operations']['point'][key]
    with counting_backend():
        counted=build_point(snapshot)
    assert [(i.operation.name,tuple(point.circuit.find_bit(b).index for b in i.qubits)) for i in point.circuit.data]==[(name,bits) for block in counted.circuit.data for name,bits,angle in block.gates()]
    assert model.analyze(snapshot)['objective']==bounds['objective']
    assert model.hits>0


@pytest.mark.parametrize('maximum',[0,1,2,3,4,7,8,15,16])
def test_final_local_index_width_all_intervals(maximum):
    q=max(1,maximum.bit_length())
    for low,high in combinations_with_replacement(range(maximum+1),2):
        rounds=(high-low).bit_length()
        for answer in range(1 << rounds):
            for level in range(rounds):
                index=low+(answer >> (level+1) << (level+1))+(1 << level)-1
                assert 0<=index<1 << (q+1)


def test_final_narrow_local_rank_saves_complete_resources():
    from qnai.final_resources import full_evaluate
    records=Records(list(range(32)),key_width=5,payload_width=0)
    tree=build_snapshot(records,fanout=4,leaf_capacity=2,learned=False)
    wide=full_evaluate(FinalSnapshot(tree,'extreme','auto',False))
    narrow=full_evaluate(FinalSnapshot(tree,'extreme','auto',True))
    assert narrow['objective_native_gates']<wide['objective_native_gates']
    assert narrow['peak_qubits']<wide['peak_qubits']


@pytest.mark.parametrize('coordinate',['absolute','local'])
@pytest.mark.parametrize('guard',['none','extreme'])
@pytest.mark.parametrize('narrow',[False,True])
def test_final_affine_full_domain_and_resource_parity(coordinate,guard,narrow):
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point,build_rank
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnli_v3.validation import pack,permutation,point_answer
    from qnli_v3.resources import native_compile
    records=Records([1,3,5,7,9,11],key_width=4,payload_width=3)
    tree=build_snapshot(records,fanout=2,leaf_capacity=3,learned=False)
    exact=FinalSnapshot(tree,guard,narrow=narrow)
    snapshot,fit=fit_frontier(exact,tree.height,0,coordinate)
    assert snapshot is not None,fit
    assert FinalSnapshot.from_dict(snapshot.to_dict()).to_dict()==snapshot.to_dict()
    query=build_point(snapshot)
    for t in range(16):
        source=pack(query.registers['query'],t)|pack(query.registers['answer'],7)
        expected=source^pack(query.registers['answer'],point_answer(records,t))
        assert permutation(query.circuit,source)==expected
    model=FinalResourceModel(records,tree.config.epsilon)
    bounds=model.analyze(snapshot)
    actual=full_evaluate(snapshot)
    model.validate(bounds,actual)
    _,expanded=native_compile(query.circuit,max_gates=None,max_logical_gates=None)
    for key in ['native_gates','peak_qubits','native_operations']:
        assert actual['operations']['point'][key]==expanded[key]


@pytest.mark.parametrize('w',[8,32,64])
def test_final_modular_coordinate_wrap_and_all_patterns(w):
    from qnai.final_fit import fit_node
    from qnai.final_model import FinalPredictor
    from qnli_v3.model import Predictor
    for ell in range(1,min(w,6)+1):
        for base in [(1 << w)-1-(1 << ell), (1 << ell)-1, 0]:
            for x in range(1 << ell):
                t=base+x
                assert ((t % (1 << ell))-(base % (1 << ell))) % (1 << ell)==x
    tree=build_snapshot(Records([(1 << w)-8,(1 << w)-5,(1 << w)-2],key_width=w),learned=False)
    bound=owned_bounds(tree.root,tree.records,'extreme')
    result=fit_node(tree.root,tree.records,'extreme','local',1)
    assert result['candidates']
    for model in result['candidates']:
        assert model.certify(tree.root.table,bound['domain'])
        raw=model.predictor
        assert raw.A>0
        for t in range(*[bound['domain'][0],bound['domain'][1]+1]):
            r=bisect_left(tree.root.table,t)
            assert raw.e_low<=r-model.predict(t)<=raw.e_high


def test_final_frozen_local_tampering_rejected():
    from qnai.final_fit import fit_frontier
    from qnai.final_model import digest
    tree=build_snapshot(Records([1,3,5,7],key_width=3),leaf_capacity=8,learned=False)
    frozen,_=fit_frontier(FinalSnapshot(tree,'extreme'),0,1,'local')
    assert frozen is not None
    for field,value in [('base',0),('coordinate','absolute')]:
        raw=frozen.to_dict()
        raw['models'][0]['model'][field]=value
        raw['snapshot_hash']=digest({k:v for k,v in raw.items() if k!='snapshot_hash'})
        with pytest.raises(ValueError):
            FinalSnapshot.from_dict(raw)


def test_final_local_coherent_payload_range_and_reference():
    import math
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_range
    from qnli_v3.validation import pack,sparse_evolve,state_error,ideal_range
    tree=build_snapshot(Records([1,3,5,7],[0,3,1,2],key_width=3,payload_width=2),learned=False)
    snapshot,_=fit_frontier(FinalSnapshot(tree,'extreme'),0,1,'local')
    assert snapshot is not None
    query=build_range(snapshot)
    reference=query.emitter.alloc_fresh(1)[0]
    initial,expected={},{}
    for j,(lo,hi) in enumerate([(0,7),(3,3),(6,1),(0,0)]):
        amplitude=(1j)**j/2
        source=pack(query.registers['lower'],lo)|pack(query.registers['upper'],hi)|((j%2) << reference)
        initial[source]=amplitude
        for address,value in ideal_range(query,tree,lo,hi).items():
            expected[address|((j%2) << reference)]=amplitude*value
    actual=sparse_evolve(query.circuit,initial,timeout=60)
    assert state_error(actual,expected)<snapshot.config.epsilon


def test_final_stage_id_distinguishes_guard_width_coordinate_and_base():
    from dataclasses import replace
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import stage_plan
    tree=build_snapshot(Records(list(range(1,32,2)),key_width=5),fanout=4,leaf_capacity=4,learned=False)
    snapshots=[FinalSnapshot(tree,g,s,n) for g,s,n in product(['none','extreme'],['auto','binary'],[False,True])]
    for coordinate in ['local','absolute']:
        model,_=fit_frontier(FinalSnapshot(tree,'extreme'),tree.height,1,coordinate)
        assert model is not None
        snapshots.append(model)
    physical={}
    for snapshot in snapshots:
        plan=stage_plan(snapshot,tree.height)
        existing=physical.setdefault(plan['stage_id'],{k:v for k,v in plan.items() if k not in ['frontier','scope','numerator_all_patterns_bound','stage_id']})
        assert existing=={k:v for k,v in plan.items() if k not in ['frontier','scope','numerator_all_patterns_bound','stage_id']}
    assert len(physical)>=6


def test_final_resource_source_mutation_and_old_schema_rejected(monkeypatch):
    import qnai.final_resources as resources
    from qnai.resource_bounds import validate_actual
    tree=build_snapshot(Records([1,2],key_width=2),learned=False)
    model=resources.FinalResourceModel(tree.records,tree.config.epsilon)
    snapshot=FinalSnapshot(tree)
    bound=model.analyze(snapshot)
    with pytest.raises(ValueError):
        validate_actual(bound,{})
    original=resources.source_hashes
    monkeypatch.setattr(resources,'source_hashes',lambda:dict(original(),injected='different'))
    with pytest.raises(ValueError,match='mutation'):
        model.analyze(snapshot)


@pytest.mark.parametrize('w',[32,64])
def test_final_high_native_bits_actual_local_circuit(w):
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point
    from qnli_v3.validation import pack,permutation,point_answer
    limit=1 << w
    tree=build_snapshot(Records([limit-11,limit-8,limit-5,limit-2],key_width=w),learned=False)
    snapshot,_=fit_frontier(FinalSnapshot(tree,'extreme'),0,1,'local')
    assert snapshot is not None
    point=build_point(snapshot)
    for t in [0,1,limit-9,limit-8,limit-7,limit-5,limit-3,limit-2,limit-1]:
        source=pack(point.registers['query'],t)|pack(point.registers['answer'],3)
        assert permutation(point.circuit,source)==source^pack(point.registers['answer'],point_answer(tree.records,t))


@pytest.mark.parametrize('fractional',[0,1,5,12])
def test_final_signed_clip_all_patterns(fractional):
    from qnli_v3.primitives import Emitter
    from qnli_v3.shared import _clip
    from qnli_v3.validation import pack,permutation
    e=Emitter()
    source,maximum,target=e.alloc(4),e.alloc(2),e.alloc(2)
    _clip(e,source,fractional,maximum,target)
    for raw,m in product(range(16),range(4)):
        value=raw if raw<8 else raw-16
        expected=max(0,min(m,value//(1 << fractional)))
        basis=pack(source,raw)|pack(maximum,m)|pack(target,3)
        assert permutation(e.qc,basis)==basis^pack(target,expected)


def test_final_translated_constraints_against_brute_force():
    from qnai.bucket_fit import coefficient_constraints,fixed_slope_intercept
    from qnli_v3.model import Predictor
    for table in [(-2,0,2),(0,0,2),(1,2,4)]:
        for f,elo,ehi in product(range(3),range(-2,2),range(-1,3)):
            if elo>ehi:
                continue
            constraints=coefficient_constraints(table,(0,4),f,elo,ehi)
            for A,B in product(range(1,5),range(-4,5)):
                p=Predictor(A,B,f,elo,ehi,len(table),(0,4))
                valid=all(elo<=bisect_left(table,t)-p.predict(t)<=ehi for t in range(5))
                if constraints['status']=='INFEASIBLE':
                    assert not valid
                else:
                    lo,hi=fixed_slope_intercept(constraints,A)
                    assert valid==((lo is None or B>=lo) and (hi is None or B<=hi))


def test_final_native_phase_and_exact_depth_agree():
    import math
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point
    from qnai.counting import counting_backend,count_resources
    from qnli_v3.resources import native_compile
    from qnli_v3.validation import pack,sparse_evolve,state_error,point_answer
    tree=build_snapshot(Records([1,3,5,7],[0,3,1,2],key_width=3,payload_width=2),learned=False)
    snapshot,_=fit_frontier(FinalSnapshot(tree,'extreme'),0,1,'local')
    point=build_point(snapshot)
    native,expanded=native_compile(point.circuit,max_gates=None,max_logical_gates=None)
    with counting_backend():
        counted=build_point(snapshot)
    metrics=count_resources(counted,depth_work_limit=None)
    assert metrics['circuit_depth']==expanded['circuit_depth']
    assert metrics['t_depth']==expanded['t_depth']
    initial,expected={},{}
    for j,t in enumerate([0,1,4,7]):
        source=pack(point.registers['query'],t)|pack(point.registers['answer'],3)
        amplitude=(1j)**j/2
        initial[source]=amplitude
        expected[source^pack(point.registers['answer'],point_answer(tree.records,t))]=amplitude
    actual=sparse_evolve(native,initial,timeout=60)
    assert state_error(actual,expected)<1e-10


def test_final_mixed_precision_invalid_prefix_total_cleanup():
    from dataclasses import replace
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import frontier_rank
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnli_v3.primitives import Emitter
    from qnli_v3.shared import _prefix_value
    from qnli_v3.validation import pack,permutation,unpack
    tree=build_snapshot(Records([0,1,3,5,6,8,10,12,15],key_width=4),fanout=3,leaf_capacity=3,learned=False)
    frozen,_=fit_frontier(FinalSnapshot(tree,'extreme'),tree.height,1,'local')
    assert len(frozen.models)>1
    models=list(frozen.models)
    models.pop(0)
    prefix,model=models[-1]
    raw=model.predictor
    models[-1]=(prefix,replace(model,predictor=replace(raw,A=raw.A << 4,B=raw.B << 4,f=raw.f+4)))
    frozen=replace(frozen,models=tuple(models))
    e=Emitter()
    threshold,prefix_bits,result,control=[e.alloc(width) for width in [4,sum(tree.path_widths),tree.records.q,1]]
    frontier_rank(e,frozen,tree.height,threshold,prefix_bits,result,control)
    lookup={_prefix_value(digits,tree.path_widths):node for digits,node in tree.frontier(tree.height)}
    public=set(threshold+prefix_bits+result+control)
    for t,address,enabled in product(range(16),range(1 << len(prefix_bits)),[0,1]):
        source=pack(threshold,t)|pack(prefix_bits,address)|pack(result,3)|pack(control,enabled)
        actual=permutation(e.qc,source)
        assert not any(actual >> bit & 1 for bit in range(e.qc.num_qubits) if bit not in public)
        assert unpack(actual,threshold)==t and unpack(actual,prefix_bits)==address and unpack(actual,control)==enabled
        node=lookup.get(address)
        if not enabled or node is None:
            assert actual==source
        else:
            bound=owned_bounds(node,tree.records,'extreme')
            if bound['active'] and bound['domain'][0]<=t<=bound['domain'][1]:
                assert actual==source^pack(result,node.start+bisect_left(node.table,t))
    model=FinalResourceModel(tree.records,tree.config.epsilon)
    model.validate(model.analyze(frozen),full_evaluate(frozen))


def test_final_wide_learned_prediction_high_bits_are_zero():
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point,stage_plan
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnli_v3.validation import pack,permutation,point_answer
    tree=build_snapshot(Records(list(range(0,128,2)),key_width=7,payload_width=0),fanout=4,leaf_capacity=16,learned=False)
    frozen,_=fit_frontier(FinalSnapshot(tree,'extreme',narrow=False),tree.height,0,'local')
    assert frozen is not None
    plan=stage_plan(frozen,tree.height)
    assert dict(plan['fields'])['error_low']<plan['local_rank_width']
    query=build_point(frozen)
    for t in [0,1,2,3,15,31,64,126,127]:
        source=pack(query.registers['query'],t)|pack(query.registers['answer'],3)
        assert permutation(query.circuit,source)==source^pack(query.registers['answer'],point_answer(tree.records,t))
    model=FinalResourceModel(tree.records,tree.config.epsilon)
    model.validate(model.analyze(frozen),full_evaluate(frozen))


def test_final_learned_early_leaf_promotion():
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnli_v3.validation import pack,permutation,point_answer
    tree=build_snapshot(Records([0,1,2,3,4,5,7,9,12,15],key_width=4,payload_width=0),fanout=3,leaf_capacity=3,learned=False)
    assert len({len(n.prefix) for n in tree.nodes if n.is_leaf})>1
    frozen,_=fit_frontier(FinalSnapshot(tree,'extreme'),tree.height,1,'local')
    assert frozen is not None
    assert any(len(prefix)<tree.height for prefix,_ in frozen.models)
    query=build_point(frozen)
    for t in range(16):
        source=pack(query.registers['query'],t)|pack(query.registers['answer'],3)
        assert permutation(query.circuit,source)==source^pack(query.registers['answer'],point_answer(tree.records,t))
    model=FinalResourceModel(tree.records,tree.config.epsilon)
    model.validate(model.analyze(frozen),full_evaluate(frozen))


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('guard',['none','extreme'])
def test_final_irregular_cache_counterexample_both_orders(reverse,guard):
    from tests.test_compiled_identity import collision_pair
    from qnai.final_kernel import stage_plan
    from qnai.final_resources import FinalResourceModel,full_evaluate
    trees=collision_pair()
    snapshots=[FinalSnapshot(tree,guard) for tree in trees]
    plans=[stage_plan(snapshot,2) for snapshot in snapshots]
    assert [r['address'] for r in plans[0]['frontier']]==[0,4]
    assert [r['address'] for r in plans[1]['frontier']]==[0,2]
    assert plans[0]['stage_id']!=plans[1]['stage_id']
    model=FinalResourceModel(trees[0].records,trees[0].config.epsilon)
    order=list(reversed(snapshots)) if reverse else snapshots
    bounds=[]
    for frozen in order:
        bound=model.analyze(frozen)
        model.validate(bound,full_evaluate(frozen))
        bounds.append(bound)
    misses=model.misses
    assert model.analyze(order[0])['certificate_id']==bounds[0]['certificate_id']
    assert model.misses==misses
    assert model.hits>=4
