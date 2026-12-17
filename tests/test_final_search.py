from dataclasses import replace

import pytest

from qnai.crossover import make_workload
from qnai.final_model import FinalSnapshot
from qnai.final_search import FinalSearch,balanced,read_json
from qnai.final_study import complete
from qnli_v3.model import Records,LayoutSpec


def test_final_shared_parent_budget_fallback_resume_and_identity(tmp_path):
    records=Records([1,2,3,6,7,9,10,13],key_width=4,payload_width=3)
    workload=make_workload(records,8,43)
    options=dict(fanout=4,leaf_capacity=4,epsilon=1e-10,cap=100000,budget=4,proposal_limit=24,bound_limit=16,trial_limit=12,workload=workload)
    parent=FinalSearch(records,output=tmp_path/'parent',**options).run()
    assert parent['status']=='COMPLETE'
    assert parent['evaluations']<=4
    for learned in [False,True]:
        search=FinalSearch(records,output=tmp_path/str(learned),parent=parent,learned=learned,**dict(options,budget=2))
        result=search.run()
        assert result['selected']['objective_native_gates']<=parent['selected']['objective_native_gates']
        assert result['evaluations']<=2
        assert result['parent_reuse']
        assert result['resource_model']['full_checks']==result['evaluations']
        replay=FinalSearch(records,output=tmp_path/str(learned),parent=parent,learned=learned,**dict(options,budget=2)).run()
        assert replay['selected']['candidate_id']==result['selected']['candidate_id']
        assert replay['reused_evaluations']==replay['evaluations']
    snapshot=FinalSnapshot.from_dict(parent['snapshot'])
    renamed=replace(snapshot,tree=replace(snapshot.tree,layout=LayoutSpec.from_snapshot(snapshot.tree,name='renamed')))
    assert renamed.circuit_id==snapshot.circuit_id
    assert complete(tmp_path/'False') is None


def test_final_caps_and_checkpoint_context_fail_closed(tmp_path):
    records=Records([0,1,3],key_width=2)
    result=FinalSearch(records,fanout=2,leaf_capacity=2,cap=1,budget=2,proposal_limit=8,bound_limit=4,output=tmp_path).run()
    assert result['selected'] is None
    assert result['status']=='NO_FEASIBLE_CANDIDATE'
    with pytest.raises(ValueError,match='context changed'):
        FinalSearch(records,fanout=2,leaf_capacity=2,cap=2,budget=2,proposal_limit=8,bound_limit=4,output=tmp_path)


def test_final_joint_structure_can_generate_learning_from_pivot_parent(tmp_path):
    records=Records(list(range(0,32,2)),key_width=5)
    options=dict(fanout=4,leaf_capacity=4,epsilon=1e-10,cap=100000,budget=6,proposal_limit=64,bound_limit=32,trial_limit=24)
    parent=FinalSearch(records,output=tmp_path/'parent',**options).run()
    search=FinalSearch(records,output=tmp_path/'learned',parent=parent,learned=True,**dict(options,budget=4))
    result=search.run()
    joint=[r for r in search.rows if r['source']=='joint_structural_cohort' and r.get('learned_nodes',0)>0]
    assert joint
    assert result['selected']['objective_native_gates']<=parent['selected']['objective_native_gates']
    assert result['evaluations']<=4
