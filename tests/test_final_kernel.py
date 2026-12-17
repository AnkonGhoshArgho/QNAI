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
@pytest.mark.parametrize('keys',[[],[0],[2,2,2,2],[0,1,1,2,3],[0,2,4,4,6,7]])
def test_final_exact_rank_and_point_circuits(guard,specialization,keys):
    from qnai.final_kernel import build_rank,build_point
    from qnli_v3.validation import pack,permutation,point_answer
    records=Records(keys,key_width=3,payload_width=3)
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
    tree=build_snapshot(Records([1,2,2,3],key_width=2,payload_width=3),fanout=3,leaf_capacity=2,learned=False)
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
def test_final_affine_full_domain_and_resource_parity(coordinate,guard):
    from qnai.final_fit import fit_frontier
    from qnai.final_kernel import build_point,build_rank
    from qnai.final_resources import FinalResourceModel,full_evaluate
    from qnli_v3.validation import pack,permutation,point_answer
    from qnli_v3.resources import native_compile
    records=Records([1,3,5,7,9,11],key_width=4,payload_width=3)
    tree=build_snapshot(records,fanout=3,leaf_capacity=3,learned=False)
    exact=FinalSnapshot(tree,guard)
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
