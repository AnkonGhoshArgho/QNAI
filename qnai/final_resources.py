from collections import Counter, OrderedDict
import time
from unittest.mock import patch

from qnli_v3.primitives import Emitter
from . import final_kernel as kernel
from .allocation_bounds import allocation_events, replay_allocations
from .counting import counting_backend, count_resources
from .crossover import source_hashes
from .final_model import digest
from .profile_cache import circuit_runtime
from .final_proof import PROVED_FINAL_SOURCES
from .resource_bounds import PROVED_KERNEL_SOURCES, native_integer_counts, interval


FORMAT = 'qnai.final_resource_bounds.v1'


def fragment(snapshot, plan):
    allocations=[]
    with counting_backend():
        e=Emitter('final_stage_certificate')
        threshold,prefix,result,control=[e.alloc(width) for width in
            (plan['key_width'],plan['prefix_width'],plan['result_width'],1)]
        with allocation_events(allocations,e):
            metadata=kernel.frontier_rank(e,snapshot,plan['depth'],threshold,prefix,result,control,plan=plan)
    logical=Counter(e.qc.count_ops())
    native=native_integer_counts(logical)
    catalogs=plan['catalogs']
    for event in e.memory_events:
        catalog=catalogs[event['category']]
        if any(event[key]!=catalog[key] for key in ('table_id','address_bits','word_bits')):
            raise AssertionError('Final physical catalog differs from emitted QROM')
    components=Counter()
    for event in e.memory_events:
        components[event['category']+'_qrom']+=native_integer_counts(e.qc.data.counts(event['start'],event['end'])).total()
    components['arithmetic_controls_cleanup']=native.total()-components.total()
    if components['arithmetic_controls_cleanup']<0:
        raise AssertionError('Overlapping QROM cost decomposition')
    probes=[dict(native_gates=2*native_integer_counts(e.qc.data.counts(a,b)).total()) for a,b in metadata.get('probe_ranges',[])]
    if len(probes)!=plan['rounds']:
        raise AssertionError('Incorrect final correction schedule')
    return dict(stage_id=plan['stage_id'],native_gates=native.total(),native_operations=dict(native),
                logical_gates=logical.total(),logical_operations=dict(logical),components=dict(components),
                probes=probes,nonprobe_native_gates=native.total()-sum(row['native_gates'] for row in probes),
                allocation_events=allocations,fragment_width=e.qc.num_qubits)


def full_evaluate(snapshot, epsilon=None):
    epsilon=snapshot.config.epsilon if epsilon is None else epsilon
    operations={}
    for name,build in [('point',kernel.build_point),('range',kernel.build_range)]:
        started=time.perf_counter()
        with counting_backend():
            query=build(snapshot)
        allowance=query.metadata.get('preparation',{}).get('native_synthesis_error_allowance',epsilon)
        metrics=count_resources(query,epsilon=allowance,depth_work_limit=0)
        metrics['emission_seconds']=time.perf_counter()-started-metrics['accounting_seconds']
        metrics['logical_state_error_bound']=query.metadata.get('preparation',{}).get('logical_state_error_bound',0)
        if metrics['logical_state_error_bound']+metrics['synthesis_operator_error_bound']>epsilon:
            raise AssertionError('Final range error exceeds application contract')
        operations[name]=metrics
    return dict(operations=operations,objective_native_gates=sum(x['native_gates'] for x in operations.values()),
                peak_qubits=max(x['peak_qubits'] for x in operations.values()))


class FinalResourceModel:
    def __init__(self,records,epsilon=1e-10,max_fragments=32,max_rows=50000):
        self.records,self.epsilon=records,epsilon
        self.context=dict(format='qnai.final_resource_context.v1',sources=source_hashes(),runtime=circuit_runtime(),
                          records=records.fingerprint,epsilon=epsilon,kernel=kernel.KERNEL)
        self.context_id=digest(self.context)
        self.fragments,self.shells=OrderedDict(),OrderedDict()
        self.max_fragments,self.max_rows=max_fragments,max_rows
        self.rows=self.hits=self.misses=self.evictions=self.analyses=self.full_checks=0
        self.seconds=0.0

    def _shell(self,snapshot,name):
        identity=(name,snapshot.guard,snapshot.height,tuple(snapshot.path_widths))
        if identity in self.shells:
            self.shells.move_to_end(identity)
            return self.shells[identity]
        events=[]
        def hole(e,tree,depth,*args,**kwargs):
            events.append(dict(op='stage',depth=depth))
            return dict(stage_hole=True)
        with counting_backend(), allocation_events(events), patch.object(kernel,'frontier_rank',hole):
            query=kernel.build_point(snapshot) if name=='point' else kernel.build_range(snapshot)
        allowance=query.metadata.get('preparation',{}).get('native_synthesis_error_allowance',self.epsilon)
        metrics=count_resources(query,epsilon=allowance,depth_work_limit=0)
        row=dict(metrics=metrics,trace=dict(events=events),logical_state_error_bound=query.metadata.get('preparation',{}).get('logical_state_error_bound',0))
        self.shells[identity]=row
        while len(self.shells)>16:
            self.shells.popitem(last=False)
        return row

    def analyze(self,snapshot):
        started=time.perf_counter()
        current=source_hashes()
        if current!=self.context['sources'] or circuit_runtime()!=self.context['runtime']:
            raise ValueError('Final resource source/runtime mutation; invalidate context')
        if snapshot.records.fingerprint!=self.records.fingerprint or snapshot.config.epsilon!=self.epsilon:
            raise ValueError('Final resource context contract mismatch')
        if not PROVED_FINAL_SOURCES or any(current.get(path)!=sha for path,sha in {**PROVED_KERNEL_SOURCES,**PROVED_FINAL_SOURCES}.items()):
            return dict(format=FORMAT,status='UNSUPPORTED',reason='Frozen primitive compiler changed',objective=interval(),operations={},stages=[])
        self.analyses+=1
        ledgers=[]
        for depth in range(snapshot.height+1):
            plan=kernel.stage_plan(snapshot,depth)
            identity=plan['stage_id']
            if identity not in self.fragments:
                self.misses+=1
                self.fragments[identity]=fragment(snapshot,plan)
                self.rows+=len(plan['frontier'])
                self.fragments[identity]['row_count']=len(plan['frontier'])
            else:
                self.hits+=1
                self.fragments.move_to_end(identity)
            ledgers.append(dict(self.fragments[identity],plan=plan))
            while self.fragments and (len(self.fragments)>self.max_fragments or self.rows>self.max_rows):
                _,removed=self.fragments.popitem(last=False)
                self.rows-=removed['row_count']
                self.evictions+=1
        operations={}
        for name,multiplicity in [('point',2),('range',4)]:
            shell=self._shell(snapshot,name)
            native=Counter(shell['metrics']['native_operations'])
            logical=Counter(shell['metrics']['logical_operations'])
            components=Counter(nonstage_shell=shell['metrics']['native_gates'])
            for ledger in ledgers:
                native.update({k:multiplicity*v for k,v in ledger['native_operations'].items()})
                logical.update({k:multiplicity*v for k,v in ledger['logical_operations'].items()})
                components.update({k:multiplicity*v for k,v in ledger['components'].items()})
            allocation=replay_allocations(shell['trace'],{d:row for d,row in enumerate(ledgers)})
            operations[name]=dict(native_gates=interval(native.total(),native.total()),logical_gates=interval(logical.total(),logical.total()),
                t_count=interval(native['t']+native['tdg'],native['t']+native['tdg']),
                peak_qubits=interval(allocation['circuit_logical_width'],allocation['circuit_logical_width']),
                peak_live_qubits=interval(allocation['peak_live_qubits'],allocation['peak_live_qubits']),
                native_operations=dict(native),logical_operations=dict(logical),components=dict(components),allocation=allocation,
                stage_multiplicity=multiplicity,synthesis_operator_error_bound=shell['metrics']['synthesis_operator_error_bound'],
                logical_state_error_bound=shell['logical_state_error_bound'],depth=None,t_depth=None)
        objective=sum(row['native_gates']['lower'] for row in operations.values())
        report=dict(format=FORMAT,status='CERTIFIED_EXACT_GATE_LEDGER',context_id=self.context_id,
                    snapshot_hash=snapshot.snapshot_hash,objective=interval(objective,objective),operations=operations,
                    stages=ledgers,pre_full_evaluation=True)
        report['certificate_id']=digest(report)
        self.seconds+=time.perf_counter()-started
        return report

    def validate(self,bounds,actual):
        if bounds.get('format')!=FORMAT or bounds.get('status')!='CERTIFIED_EXACT_GATE_LEDGER':
            raise ValueError('No supported final resource certificate')
        for name,predicted in bounds['operations'].items():
            measured=actual['operations'][name]
            for key in ['native_gates','logical_gates','t_count','peak_qubits','peak_live_qubits']:
                if predicted[key]!=interval(measured[key],measured[key]):
                    raise AssertionError('False final resource certificate: '+name+':'+key)
            for key in ['native_operations','logical_operations']:
                if Counter(predicted[key])!=Counter(measured[key]):
                    raise AssertionError('False final histogram certificate')
            if sum(predicted['components'].values())!=measured['native_gates']:
                raise AssertionError('Incomplete final component ledger')
        self.full_checks+=1

    def report(self):
        return dict(context_id=self.context_id,analyses=self.analyses,full_checks=self.full_checks,hits=self.hits,
                    misses=self.misses,evictions=self.evictions,retained_rows=self.rows,fragments=len(self.fragments),
                    fragment_seconds=self.seconds,full_queries_constructed_for_prediction=0)
