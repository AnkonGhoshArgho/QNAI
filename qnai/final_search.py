from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import time

from qnli_v3.model import BuilderConfig,LayoutSpec,TreeSpec,build_snapshot
from .final_fit import fit_frontier
from .final_kernel import stage_plan
from .final_model import FinalSnapshot,digest
from .final_resources import FinalResourceModel,full_evaluate
from .final_validation import validate_workload
from .layout_search import _map,_collapse


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    raw=gzip.compress(raw,mtime=0) if path.suffix=='.gz' else raw+b'\n'
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_bytes(raw)
    temporary.replace(path)


def read_json(path):
    path=Path(path)
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def candidate_key(row):
    return row['objective_native_gates'],row['peak_qubits'],row['candidate_id']


def pareto(rows):
    return [r['candidate_id'] for r in rows if r.get('status')=='FEASIBLE' and not any(
        s.get('status')=='FEASIBLE' and s['objective_native_gates']<=r['objective_native_gates'] and s['peak_qubits']<=r['peak_qubits']
        and (s['objective_native_gates']<r['objective_native_gates'] or s['peak_qubits']<r['peak_qubits']) for s in rows)]


def balanced(records,fanout,leaf_capacity,epsilon):
    config=BuilderConfig(fanouts=(fanout,),leaf_capacity=leaf_capacity,precisions=(0,),epsilon=epsilon,precision_policy='auto')
    return FinalSnapshot(build_snapshot(records,config=config,learned=False))


class FinalSearch:
    def __init__(self,records,*,fanout=128,leaf_capacity=16,epsilon=1e-10,cap=100000,budget=16,
                 proposal_limit=128,bound_limit=64,fit_limit=1000000,trial_limit=48,
                 output,coordinates=('local','absolute'),learned=False,parent=None,fit_method='bucket',fixed=False,workload=None):
        if min(fanout-1,leaf_capacity,cap,budget,proposal_limit,bound_limit,fit_limit,trial_limit)<1:
            raise ValueError('Invalid final search limits')
        self.records,self.fanout,self.leaf_capacity,self.epsilon=records,fanout,leaf_capacity,epsilon
        self.cap,self.budget,self.proposal_limit,self.bound_limit=cap,budget,proposal_limit,bound_limit
        self.fit_limit,self.trial_limit,self.coordinates,self.learned=fit_limit,trial_limit,tuple(coordinates),learned
        self.fit_method,self.fixed=fit_method,fixed
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.model=FinalResourceModel(records,epsilon)
        self.rows,self.pending,self.evaluated,self.seen=[],[],{},set()
        self.fits=self.fit_trials=self.fit_pairs=self.full_calls=self.reused=0
        self.started=time.perf_counter()
        self.fit_seconds=self.emission_seconds=self.write_seconds=0.0
        self.parent=parent
        self.workload=workload
        self.context=dict(format='qnai.final_search.v1',resource_context=self.model.context_id,fanout=fanout,
            leaf_capacity=leaf_capacity,cap=cap,budget=budget,proposal_limit=proposal_limit,bound_limit=bound_limit,
            fit_limit=fit_limit,trial_limit=trial_limit,coordinates=list(coordinates),learned=learned,fixed=fixed,fit_method=fit_method,
            parent=None if parent is None else parent['selected']['candidate_id'],workload=None if workload is None else workload['fingerprint'])
        context_path=self.output/'context.json'
        if context_path.exists() and read_json(context_path)!=self.context:
            raise ValueError('Final checkpoint context changed')
        write_json(context_path,self.context)
        if parent is not None:
            if parent.get('source_context',{}).get('sources')!=self.model.context['sources']:
                raise ValueError('Common parent source identity changed')
            selected=dict(parent['selected'],source='charged_common_parent',parent_reuse=True)
            snapshot=FinalSnapshot.from_dict(parent['snapshot'])
            if snapshot.records.fingerprint!=records.fingerprint or selected['peak_qubits']>cap or selected['learned_nodes']:
                raise ValueError('Invalid exact common parent')
            self.evaluated[selected['candidate_id']]=selected
            self._save_snapshot(snapshot)

    def _save_snapshot(self,snapshot):
        write_json(self.output/'snapshots'/(snapshot.circuit_id+'.json.gz'),snapshot.to_dict())

    def _load(self,identity):
        return FinalSnapshot.from_dict(read_json(self.output/'snapshots'/(identity+'.json.gz')))

    def _row(self,source,details=None):
        if len(self.rows)>=self.proposal_limit:
            return None
        row=dict(proposal_id=len(self.rows),source=source,details=details or {},status='GENERATED',
                 certification_status='NOT_ATTEMPTED',evaluation_status='NOT_EVALUATED')
        self.rows.append(row)
        return row

    def flush(self):
        started=time.perf_counter()
        write_json(self.output/'audit.json.gz',dict(context=self.context,rows=self.rows,model=self.model.report(),
            full_calls=self.full_calls,cache_reuses=self.reused,fit_nodes=self.fits,fit_trials=self.fit_trials,fit_pairs=self.fit_pairs))
        self.write_seconds+=time.perf_counter()-started

    def submit(self,snapshot,source,details=None):
        row=self._row(source,details)
        if row is None:
            return
        identity=snapshot.circuit_id
        row.update(candidate_id=identity,learned_nodes=len(snapshot.models),tree_height=snapshot.height,
                   node_count=len(snapshot.nodes),guard=snapshot.guard,narrow=snapshot.narrow,specialization=snapshot.specialization)
        if identity in self.seen or identity in self.evaluated:
            row.update(status='DUPLICATE',reason='IDENTICAL_FROZEN_CIRCUIT',certification_status='PASS')
            return
        self.seen.add(identity)
        if self.model.analyses>=self.bound_limit:
            row.update(status='OMITTED_BOUND_LIMIT',reason='BOUND_ANALYSIS_LIMIT')
            return
        bounds=self.model.analyze(snapshot)
        row.update(certification_status='PASS',bound_status=bounds['status'])
        if bounds['status']!='CERTIFIED_EXACT_GATE_LEDGER':
            row.update(status='UNSUPPORTED',reason=bounds.get('reason'))
            return
        self._save_snapshot(snapshot)
        stage_ids=[]
        for ledger in bounds['stages']:
            stage_ids.append(ledger['stage_id'])
            stage_path=self.output/'stages'/(ledger['stage_id']+'.json.gz')
            if not stage_path.exists():
                write_json(stage_path,ledger)
        row.update(status='CERTIFIED',objective_native_gates=bounds['objective']['lower'],
            peak_qubits=max(v['peak_qubits']['lower'] for v in bounds['operations'].values()),
            pre_full_certificate=dict(format=bounds['format'],certificate_id=bounds['certificate_id'],context_id=bounds['context_id'],
                snapshot_hash=identity,objective=bounds['objective'],operations=bounds['operations'],stage_ids=stage_ids),
            correction_bounds=[dict(depth=x['plan']['depth'],old_width=max((n['bound']['old_width'] for n in x['plan']['frontier']),default=0),
                maximum=x['plan']['maximum'],rounds=x['plan']['rounds'],coordinate=x['plan']['coordinate'],
                coordinate_width=x['plan']['coordinate_width'],fractional=x['plan']['fractional'],
                local_rank_width=x['plan']['local_rank_width'],descriptor_width=sum(w for _,w in x['plan']['fields']),
                blocker_count=sum(n['correction_bound']>=(1 << (x['plan']['rounds']-1)) for n in x['plan']['frontier']) if x['plan']['rounds'] else 0)
                for x in bounds['stages']])
        self.pending.append((identity,snapshot,row,bounds))
        self.flush()

    def _evaluate_one(self):
        if not self.pending or self.full_calls>=self.budget:
            return False
        feasible=[entry for entry in self.pending if entry[2]['peak_qubits']<=self.cap]
        pool=feasible or self.pending
        learned_pool=[entry for entry in pool if entry[2]['learned_nodes']>0]
        if self.learned and self.full_calls % 4 == 0 and learned_pool:
            pool=learned_pool
        entry=min(pool,key=lambda entry:(entry[2]['objective_native_gates'],entry[2]['peak_qubits'],entry[0]))
        identity,snapshot,row,bounds=entry
        self.pending.remove(entry)
        cache=self.output/'evaluations'/(identity+'.json.gz')
        if cache.exists():
            saved=read_json(cache)
            if saved['context_id']!=self.model.context_id or saved['snapshot_hash']!=identity:
                raise ValueError('Invalid complete evaluation checkpoint')
            actual=saved['actual']
            self.reused+=1
        else:
            started=time.perf_counter()
            actual=full_evaluate(snapshot)
            self.emission_seconds+=time.perf_counter()-started
            write_json(cache,dict(context_id=self.model.context_id,snapshot_hash=identity,actual=actual))
        self.full_calls+=1
        self.model.validate(bounds,actual)
        validation=None if self.workload is None else validate_workload(snapshot,self.workload)
        row.update(actual,query_validation=validation,evaluation_status='COMPLETE_CIRCUIT_COSTED',resource_validation='EXACT_PARITY',
                   status='FEASIBLE' if actual['peak_qubits']<=self.cap else 'REJECTED_CAP',
                   reason=None if actual['peak_qubits']<=self.cap else 'COMPLETE_CIRCUIT_WIDTH_EXCEEDS_CAP')
        self.evaluated[identity]=row
        self.flush()
        return True

    def _beam(self):
        rows=[r for r in self.evaluated.values() if r['status']=='FEASIBLE']
        if not rows:
            return []
        ordered=sorted(rows,key=candidate_key)
        priority=[ordered[0],min(rows,key=lambda r:(r['peak_qubits'],candidate_key(r)))]
        for predicate in [lambda r:r['learned_nodes']==0,lambda r:r['learned_nodes']>0]:
            eligible=[r for r in ordered if predicate(r)]
            if eligible:
                priority.append(eligible[0])
        result=[]
        for r in priority+ordered:
            if r['candidate_id'] not in result:
                result.append(r['candidate_id'])
        return result[:4]

    def _exact_options(self,snapshot):
        exact=replace(snapshot,models=())
        for guard in [exact.guard,*[g for g in ['none','extreme'] if g!=exact.guard]]:
            for specialization in ['auto','binary']:
                yield replace(exact,guard=guard,specialization=specialization),'exact_kernel_alternative',dict(guard=guard,specialization=specialization)

    def _structural(self,snapshot):
        root=LayoutSpec.from_snapshot(snapshot.tree).root
        maxleaf=max((node.m for node in snapshot.nodes if node.is_leaf),default=0)
        for depth in reversed(range(snapshot.height)):
            yield _collapse(root,depth,False,0),'collapse_frontier',dict(depth=depth)
        for depth in reversed(range(snapshot.height+1)):
            for divisor in [2,max(2,math.isqrt(self.fanout))]:
                def split(node,level):
                    if level!=depth or node.children or node.end-node.start<2:
                        return node
                    count=min(divisor,node.end-node.start)
                    edges=[node.start+(node.end-node.start)*i//count for i in range(count+1)]
                    return replace(node,children=tuple(TreeSpec(a,b,learned=False) for a,b in zip(edges,edges[1:])),learned=False,precision=None)
                yield _map(root,split),'split_frontier',dict(depth=depth,divisor=divisor)

    def _build(self,root,source,details,guard):
        try:
            tree=build_snapshot(self.records,config=BuilderConfig(fanouts=(self.fanout,),leaf_capacity=self.leaf_capacity,
                precisions=(0,),epsilon=self.epsilon),learned=False,layout=LayoutSpec(root,name=source))
            return FinalSnapshot(tree,guard)
        except (ValueError,OverflowError,RecursionError) as error:
            row=self._row(source,details)
            if row is not None:
                row.update(status='REJECTED_CERTIFICATE',reason=str(error),certification_status='FAIL')
            return None

    def _learned_options(self,snapshot):
        stages=[stage_plan(snapshot,d) for d in range(snapshot.height+1)]
        stages.sort(key=lambda p:(-sum(len(c['rows']) for c in p['catalogs'].values()),-p['depth']))
        for plan in stages:
            if not any(row['bound']['width']>1 for row in plan['frontier']):
                row=self._row('cohort_domain',dict(depth=plan['depth']))
                if row is not None:
                    row.update(status='REJECTED_FIT',reason='ONLY_EXACT_CONSTANT_OR_PIVOT_DOMAINS',certification_status='NO_MODEL')
                continue
            targets=sorted({max(0,plan['rounds']-1),max(0,plan['rounds']-2)})
            for target in targets:
                for coordinate in self.coordinates:
                    if self.fit_trials>=self.fit_limit:
                        return
                    start=time.perf_counter()
                    candidate,fit=fit_frontier(snapshot,plan['depth'],target,coordinate,method=self.fit_method,
                        trial_limit=self.trial_limit,fit_limit=self.fit_limit-self.fit_trials)
                    self.fit_seconds+=time.perf_counter()-start
                    self.fits+=fit.get('nodes',0)
                    self.fit_trials+=fit.get('trials',0)
                    self.fit_pairs+=fit.get('pairs',0)
                    if candidate is None:
                        row=self._row('cohort_fit',dict(depth=plan['depth'],target_rounds=target,coordinate=coordinate,fit=fit))
                        if row is not None:
                            row.update(status='REJECTED_FIT',reason=fit['status'],certification_status='NO_MODEL')
                    else:
                        yield candidate,'cohort_fit',dict(depth=plan['depth'],target_rounds=target,coordinate=coordinate,fit=fit)

    def _fill(self,target):
        while self.full_calls<min(target,self.budget) and self._evaluate_one():
            pass

    def run(self):
        if self.parent is None:
            base=balanced(self.records,self.fanout,self.leaf_capacity,self.epsilon)
            self.submit(base,'balanced_owned_fallback')
            self._fill(1)
            for candidate,source,details in self._exact_options(base):
                self.submit(candidate,source,details)
            fanouts=list(dict.fromkeys([self.fanout,max(2,math.isqrt(self.fanout)),2]))
            capacities=list(dict.fromkeys([self.leaf_capacity,max(1,self.leaf_capacity//2),max(1,self.leaf_capacity//4),max(1,self.leaf_capacity//8)]))
            for capacity in capacities:
                for fanout in fanouts:
                    candidate=balanced(self.records,fanout,capacity,self.epsilon)
                    self.submit(candidate,'diverse_exact_seed',dict(fanout=fanout,leaf_capacity=capacity))
                    self.submit(replace(candidate,guard='extreme'),'diverse_exact_seed_guarded',dict(fanout=fanout,leaf_capacity=capacity))
                    if len(self.pending)>=8:
                        self._fill(min(self.budget,self.full_calls+2))
            self._fill(max(1,self.budget//2))
        for step in range(3):
            if self.full_calls>=self.budget or self.model.analyses>=self.bound_limit or len(self.rows)>=self.proposal_limit:
                break
            parents=self._beam()
            for identity in parents:
                parent=self._load(identity)
                if self.learned:
                    for candidate,source,details in self._learned_options(parent):
                        self.submit(candidate,source,dict(details,parent=identity,step=step))
                        if len(self.pending)>=8:
                            self._fill(min(self.budget,self.full_calls+1))
                        if self.full_calls>=self.budget or self.model.analyses>=self.bound_limit or len(self.rows)>=self.proposal_limit:
                            break
                if self.fixed:
                    continue
                for candidate,source,details in self._exact_options(parent):
                    self.submit(candidate,source,dict(details,parent=identity,step=step))
                joint_proposals=0
                for root,source,details in self._structural(parent):
                    candidate=self._build(root,source,details,parent.guard)
                    if candidate is not None:
                        self.submit(candidate,source,dict(details,parent=identity,step=step))
                        terminal=stage_plan(candidate,candidate.height)
                        if (self.learned and joint_proposals<max(1,math.isqrt(self.budget))
                                and terminal['maximum']>1 and self.model.analyses<self.bound_limit):
                            joint_proposals+=1
                            target=max(0,terminal['rounds']-1)
                            for coordinate in self.coordinates:
                                start=time.perf_counter()
                                fitted,fit=fit_frontier(candidate,candidate.height,target,coordinate,method=self.fit_method,
                                    trial_limit=self.trial_limit,fit_limit=max(0,self.fit_limit-self.fit_trials))
                                self.fit_seconds+=time.perf_counter()-start
                                self.fits+=fit.get('nodes',0)
                                self.fit_trials+=fit.get('trials',0)
                                self.fit_pairs+=fit.get('pairs',0)
                                info=dict(details,parent=identity,step=step,coordinate=coordinate,target_rounds=target,fit=fit)
                                if fitted is None:
                                    row=self._row('joint_structural_cohort',info)
                                    if row is not None:
                                        row.update(status='REJECTED_FIT',reason=fit['status'],certification_status='NO_MODEL')
                                else:
                                    self.submit(fitted,'joint_structural_cohort',info)
                    if len(self.pending)>=8:
                        self._fill(min(self.budget,self.full_calls+1))
                    if self.full_calls>=self.budget or self.model.analyses>=self.bound_limit or len(self.rows)>=self.proposal_limit:
                        break
            self._fill(min(self.budget,self.full_calls+max(1,(self.budget-self.full_calls+2-step)//max(1,3-step))))
        self._fill(self.budget)
        for _,_,row,_ in self.pending:
            row.update(status='CERTIFIED_UNEVALUATED',reason='FULL_EVALUATION_BUDGET_OR_FINITE_SEARCH_END')
        feasible=[row for row in self.evaluated.values() if row['status']=='FEASIBLE']
        selected=min(feasible,key=candidate_key) if feasible else None
        self.flush()
        result=dict(context=self.context,selected=selected,snapshot=None if selected is None else self._load(selected['candidate_id']).to_dict(),
            status='COMPLETE' if selected is not None else 'NO_FEASIBLE_CANDIDATE',evaluations=self.full_calls,
            reused_evaluations=self.reused,parent_reuse=self.parent is not None,proposal_count=len(self.rows),
            fit_nodes=self.fits,fit_trials=self.fit_trials,fit_pairs=self.fit_pairs,resource_model=self.model.report(),
            pareto=pareto(list(self.evaluated.values())),seconds=time.perf_counter()-self.started,
            fit_seconds=self.fit_seconds,full_emission_seconds=self.emission_seconds,write_seconds=self.write_seconds,
            source_context=self.model.context,heuristic=True,exact_parent_retained=self.parent is not None)
        write_json(self.output/'search_result.json.gz',result)
        return result
