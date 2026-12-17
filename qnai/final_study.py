import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import threading
import time

import numpy as np

from qnli_v3.datasets import verify_source,_identity
from qnli_v3.model import Records
from .crossover import ROOT,make_workload,source_hashes,nested_ordinals
from .final_kernel import stage_plan
from .final_model import FinalSnapshot,digest
from .final_resources import FinalResourceModel,full_evaluate
from .final_search import FinalSearch,balanced,read_json,write_json
from .final_validation import validate_workload
from .profile_cache import circuit_runtime


ARMS=('E0','E+','L+')


def rss():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=='darwin' else value*1024


def worker(job_path):
    job=read_json(job_path)
    output=Path(job['output'])
    if job['sources']!=source_hashes() or job['runtime']!=circuit_runtime():
        raise ValueError('Worker source/runtime identity differs from frozen job')
    records=Records.from_dict(read_json(job['records_path']))
    if records.fingerprint!=job['records_fingerprint']:
        raise ValueError('Worker sample identity mismatch')
    workload=make_workload(records,job['query_count'],43)
    if workload['fingerprint']!=job['workload_fingerprint']:
        raise ValueError('Worker trace identity mismatch')
    was_cold=not any((output/'search/evaluations').glob('*.gz'))
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(.5):
            write_json(output/'heartbeat.json',dict(peak_rss_bytes=rss()))
    thread=threading.Thread(target=heartbeat,daemon=True)
    thread.start()
    started=time.perf_counter()
    arm=job['arm']
    parent=None if not job.get('parent_path') else read_json(job['parent_path'])
    if arm in ['A1','Flat']:
        capacity=records.n if arm=='Flat' else job['leaf_capacity']
        snapshot=balanced(records,job['fanout'],max(1,capacity),job['epsilon'])
        search=FinalSearch(records,fanout=job['fanout'],leaf_capacity=job['leaf_capacity'],epsilon=job['epsilon'],cap=job['cap'],
            budget=4,proposal_limit=8,bound_limit=8,output=output/'search',workload=workload)
        for guard,specialization in [('none','auto'),('extreme','auto'),('none','binary'),('extreme','binary')]:
            search.submit(replace(snapshot,guard=guard,specialization=specialization),'balanced_kernel_diagnostic')
        search._fill(4)
        feasible=[row for row in search.evaluated.values() if row['status']=='FEASIBLE']
        from .final_search import candidate_key
        chosen=min(feasible,key=candidate_key) if feasible else None
        result=dict(status='COMPLETE' if chosen else 'NO_FEASIBLE_CANDIDATE',selected=chosen,
                    snapshot=None if chosen is None else search._load(chosen['candidate_id']).to_dict(),
                    evaluations=search.full_calls,proposal_count=len(search.rows),resource_model=search.model.report(),seconds=time.perf_counter()-started)
        search.flush()
    elif arm=='L-remove':
        selected=FinalSnapshot.from_dict(parent['snapshot'])
        alternatives=[]
        model=FinalResourceModel(records,job['epsilon'])
        for guard in ['none','extreme']:
            for specialization in ['auto','binary']:
                snapshot=replace(selected,models=(),guard=guard,specialization=specialization)
                bounds=model.analyze(snapshot)
                actual=full_evaluate(snapshot)
                model.validate(bounds,actual)
                validation=validate_workload(snapshot,workload)
                alternatives.append(dict(snapshot=snapshot.to_dict(),actual=actual,validation=validation))
        feasible=[r for r in alternatives if r['actual']['peak_qubits']<=job['cap']]
        chosen=min(feasible,key=lambda r:(r['actual']['objective_native_gates'],r['actual']['peak_qubits'],r['snapshot']['snapshot_hash']),default=None)
        result=dict(status='COMPLETE' if chosen else 'NO_FEASIBLE_CANDIDATE',alternatives=alternatives,
            selected=None if chosen is None else dict(chosen['actual'],candidate_id=chosen['snapshot']['snapshot_hash'],learned_nodes=0,tree_height=selected.height),
            snapshot=None if chosen is None else chosen['snapshot'],evaluations=4,resource_model=model.report(),seconds=time.perf_counter()-started)
    else:
        search=FinalSearch(records,fanout=job['fanout'],leaf_capacity=job['leaf_capacity'],epsilon=job['epsilon'],
            cap=job['cap'],budget=job['parent_budget'] if arm=='E0' else job['post_budget'],proposal_limit=job['proposal_limit'],
            bound_limit=job['bound_limit'],fit_limit=job['fit_limit'],trial_limit=job['trial_limit'],
            output=output/'search',coordinates=('absolute',) if arm=='L-abs' else ('local','absolute'),
            learned=arm in ['L+','L-abs','L-fixed'],parent=parent,fit_method=job.get('fit_method','bucket'),fixed=arm=='L-fixed',workload=workload)
        result=search.run()
    result.update(arm=arm,dataset=job['dataset'],records=records.n,fanout=job['fanout'],cap=job['cap'],
        cap_mode=job['cap_mode'],source=job['source'],workload_fingerprint=workload['fingerprint'],
        source_identity=digest(job['sources']),runtime=job['runtime'],sample_fingerprint=records.fingerprint,
        parent_charged_evaluations=0 if parent is None or arm=='L-remove' else parent['evaluations'],
        host_scope='Isolated worker: offline fitting, certification, symbolic circuits, serialization; no hardware execution',
        cold_process=True,cold_cache=was_cold,hardware_throughput=None,
        epsilon=job['epsilon'],query_count=job['query_count'],payload_width=records.payload_width,key_width=records.key_width)
    if result.get('snapshot') is not None:
        snapshot=FinalSnapshot.from_dict(result['snapshot'])
        result['query_validation']=validate_workload(snapshot,workload)
        sizes={}
        fanouts={}
        models={}
        for node in snapshot.nodes:
            if node.is_leaf:
                sizes[str(node.m)]=sizes.get(str(node.m),0)+1
            else:
                fanouts[str(len(node.children))]=fanouts.get(str(len(node.children)),0)+1
            model=snapshot.model(node)
            if model is not None:
                key=f'{len(node.prefix)}:{model.coordinate}'
                models[key]=models.get(key,0)+1
        result.update(leaf_sizes=sizes,realized_fanouts=fanouts,models_by_depth_type=models)
    write_json(output/'result.json.gz',result)
    result['worker_seconds']=time.perf_counter()-started
    result['worker_rss_high_water_bytes']=rss()
    result['rss_scope']='Worker process ru_maxrss after first complete result serialization; parent samples RSS until exit separately'
    result['persisted_bytes_before_final_status']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    write_json(output/'result.json.gz',result)
    write_json(output/'worker_finished.json',dict(status='COMPLETE',peak_rss_bytes=rss(),seconds=time.perf_counter()-started))
    stop.set()
    thread.join(timeout=1)
    print(json.dumps(dict(arm=arm,dataset=job['dataset'],n=records.n,cap=job['cap'],status=result['status'],
        gates=None if result['selected'] is None else result['selected']['objective_native_gates'],
        qubits=None if result['selected'] is None else result['selected']['peak_qubits'],seconds=time.perf_counter()-started)),flush=True)


def complete(path):
    path=Path(path)
    status=path/'worker_status.json'
    result=path/'result.json.gz'
    if not status.exists() or not result.exists() or read_json(status)['status']!='COMPLETE':
        return None
    record=read_json(status)
    if hashlib.sha256(result.read_bytes()).hexdigest()!=record['result_sha256']:
        raise ValueError('Final terminal result checksum mismatch')
    return read_json(result)


def launch(job,remaining,timeout,rss_gb):
    output=Path(job['output'])
    output.mkdir(parents=True,exist_ok=True)
    job_path=output/'job.json'
    write_json(job_path,job)
    prior=list(output.glob('attempt_*.json'))
    if prior:
        for name in ['audit.json.gz','context.json']:
            previous=output/'search'/name
            if previous.exists():
                target=output/'attempt_archive'/f'{len(prior)-1:03d}'/name
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    target.write_bytes(previous.read_bytes())
    heartbeat_path=output/'heartbeat.json'
    if heartbeat_path.exists():
        heartbeat_path.unlink()
    started=time.monotonic()
    reason=None
    maximum_rss=0
    with (output/f'worker_{len(prior):03d}.log').open('w') as stream:
        process=subprocess.Popen([sys.executable,'-m','qnai.final_study','--worker',str(job_path)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                elapsed=time.monotonic()-started
                if elapsed>=min(remaining,timeout):
                    reason='GLOBAL_TIME_LIMIT' if remaining<=timeout else 'CASE_TIMEOUT'
                    break
                if (output/'heartbeat.json').exists():
                    maximum_rss=max(maximum_rss,read_json(output/'heartbeat.json')['peak_rss_bytes'])
                    if maximum_rss>rss_gb*1024**3:
                        reason='RSS_LIMIT'
                        break
                time.sleep(.25)
        except KeyboardInterrupt:
            reason='INTERRUPTED'
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    result=output/'result.json.gz'
    event=dict(status=reason or ('COMPLETE' if process.returncode==0 and result.exists() else 'FAILED'),
               exit_code=process.returncode,elapsed_seconds=time.monotonic()-started,observed_rss_high_water_bytes=maximum_rss,
               job_id=digest(job),arm=job['arm'],output=str(output),
               result_sha256=hashlib.sha256(result.read_bytes()).hexdigest() if result.exists() else None)
    write_json(output/'worker_status.json',event)
    write_json(output/f'attempt_{len(prior):03d}.json',event)
    return event


def summarize(output):
    output=Path(output)
    rows=[]
    for folder in sorted((output/'cases').glob('*/*/*/*')):
        result=complete(folder)
        if result is None:
            continue
        selected=result['selected']
        rows.append(dict(dataset=result['dataset'],records=result['records'],fanout=result['fanout'],cap_mode=result['cap_mode'],cap=result['cap'],
            arm=result['arm'],status=result['status'],gates=None if selected is None else selected['objective_native_gates'],
            qubits=None if selected is None else selected['peak_qubits'],learned_nodes=None if selected is None else selected['learned_nodes'],
            height=None if selected is None else selected.get('tree_height'),evaluations=result['evaluations'],
            parent_charged_evaluations=result['parent_charged_evaluations'],seconds=result['worker_seconds'],
            peak_rss_bytes=result['worker_rss_high_water_bytes'],source_identity=result['source_identity']))
    groups={}
    for row in rows:
        groups.setdefault((row['dataset'],row['records'],row['fanout'],row['cap_mode']),{})[row['arm']]=row
    comparisons=[]
    for key,arms in sorted(groups.items()):
        exact,learned=arms.get('E+'),arms.get('L+')
        if exact is None or learned is None or exact['status']!='COMPLETE' or learned['status']!='COMPLETE':
            continue
        if exact['source_identity']!=learned['source_identity'] or exact['cap']!=learned['cap']:
            raise ValueError('Mismatched final comparison identity or cap')
        rg,rq=learned['gates']/exact['gates'],learned['qubits']/exact['qubits']
        decision=('GATE/QUBIT TRADE-OFF' if rg<1 and rq>1 else 'LEARNED ADVANTAGE') if rg<1 and learned['learned_nodes'] else 'EXACT PREFERRED'
        comparisons.append(dict(dataset=key[0],records=key[1],fanout=key[2],cap_mode=key[3],gate_ratio=rg,qubit_ratio=rq,
            decision=decision,learning_attribution='REQUIRES_COMPLETED_L_REMOVE_AND_SAME_TOPOLOGY_EXACT_SELECTION'))
    report=dict(rows=rows,comparisons=comparisons,scope='Only terminal checksum-valid complete arms; no throughput or automatic crossover claim')
    write_json(output/'summary.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(prog='qnai final-study')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--datasets',nargs='+',choices=['books','facebook'],default=['books','facebook'])
    parser.add_argument('--time-budget',type=float,default=5400)
    parser.add_argument('--case-timeout',type=float,default=300)
    parser.add_argument('--max-rss-gb',type=float,default=4)
    parser.add_argument('--parent-budget',type=int,default=16)
    parser.add_argument('--post-budget',type=int,default=8)
    parser.add_argument('--proposal-limit',type=int,default=128)
    parser.add_argument('--bound-limit',type=int,default=64)
    parser.add_argument('--fit-limit',type=int,default=1000000)
    parser.add_argument('--trial-limit',type=int,default=48)
    parser.add_argument('--leaf-capacity',type=int,default=16)
    parser.add_argument('--epsilon',type=float,default=1e-10)
    parser.add_argument('--query-count',type=int,default=64)
    parser.add_argument('--wide-cap',type=int,default=100000)
    parser.add_argument('--sizes',nargs='+',type=int,default=[1000,2000,4000,8000,16000,32000,64000])
    parser.add_argument('--books',type=Path,default=ROOT.parent/'qnli_v2/data/sosd/books_200M_uint32')
    parser.add_argument('--facebook',type=Path,default=ROOT.parent/'qnli_v2/data/sosd/fb_200M_uint64')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--summarize',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(argv)
    if args.worker:
        worker(args.worker)
        return 0
    if args.summarize:
        print(json.dumps(summarize(args.summarize)['comparisons'],indent=2))
        return 0
    if min(args.time_budget,args.case_timeout,args.max_rss_gb,args.parent_budget,args.post_budget,args.proposal_limit,
           args.bound_limit,args.fit_limit,args.trial_limit,args.leaf_capacity,args.query_count,args.wide_cap)<=0 or not 0<args.epsilon<1:
        parser.error('All resource/search limits must be positive; epsilon must be between zero and one')
    if not args.sizes or any(n<1 for n in args.sizes) or any(a>=b for a,b in zip(args.sizes,args.sizes[1:])):
        parser.error('--sizes must be strictly increasing positive sizes')
    output=args.resume or args.output
    if output is None:
        parser.error('--output or --resume is required')
    output=output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    settings={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(args).items() if k not in ['worker','resume','output','summarize','time_budget']}
    identity=dict(format='qnai.final_study.v1',settings=settings,sources=source_hashes(),runtime=circuit_runtime())
    manifest=output/'manifest.json'
    if manifest.exists() and read_json(manifest)!=identity:
        raise ValueError('Frozen final-study settings/source/runtime changed')
    write_json(manifest,identity)
    events=[]
    if (output/'campaign.json').exists():
        events=read_json(output/'campaign.json')['attempts']
    def consumed():
        return sum(event['elapsed_seconds'] for event in events)
    sources={}
    def checkpoint(status):
        write_json(output/'campaign.json',dict(status=status,attempts=events,cumulative_guarded_seconds=consumed(),
            cumulative_allowance=args.time_budget,source_identity=digest(identity['sources'])))
        summarize(output)
    checkpoint('RUNNING')
    for dataset in args.datasets:
        name='books_200M_uint32' if dataset=='books' else 'fb_200M_uint64'
        sources[dataset]=verify_source(getattr(args,dataset),name)
    write_json(output/'sources.json',{k:dict(v) for k,v in sources.items()})
    samples={}
    def sample(dataset,n,packaged=False):
        key=dataset,n,packaged
        if key in samples:
            return samples[key]
        source=sources[dataset]
        if _identity(getattr(args,dataset).resolve())!=source.identity:
            raise ValueError('Verified SOSD source changed during campaign')
        if packaged:
            source_path=ROOT/'results/real_release'/('books_200M_uint32_8' if dataset=='books' else 'fb_200M_uint64_8')/'records.json'
            raw=subprocess.check_output(['git','show','HEAD:'+str(source_path.relative_to(ROOT))],cwd=ROOT)
            if raw!=source_path.read_bytes():
                raise ValueError('Packaged sample differs from committed artifact')
            records=Records.from_dict(json.loads(raw))
        else:
            ordinals=np.sort(nested_ordinals(source['source_records'],n,42))
            values=np.memmap(getattr(args,dataset),dtype=f"<u{source['native_key_width']//8}",offset=8,mode='r',shape=(source['source_records'],))
            records=Records(tuple(map(int,values[ordinals])),tuple(map(int,ordinals)),source['native_key_width'],32)
            del values
        values=np.memmap(getattr(args,dataset),dtype=f"<u{source['native_key_width']//8}",offset=8,mode='r',shape=(source['source_records'],))
        if tuple(map(int,values[list(records.payloads)]))!=records.keys:
            raise AssertionError('Source ordinal integrity failure')
        del values
        path=output/'samples'/f'{dataset}_{n}_{packaged}.json'
        write_json(path,records.to_dict())
        workload=make_workload(records,args.query_count,43)
        write_json(path.with_name(path.stem+'_workload.json'),workload)
        samples[key]=(records,path,workload)
        return samples[key]
    interrupted=False
    def run(dataset,n,f,cap_mode,cap,arm,parent_path=None,packaged=False,repeat=False):
        nonlocal interrupted
        folder=output/'cases'/dataset/f'{n}_{f}'/(cap_mode+('_cold_repeat' if repeat else ''))/arm
        prior=complete(folder)
        if prior is not None:
            return prior,folder/'result.json.gz'
        if interrupted or consumed()>=args.time_budget:
            return None,folder/'result.json.gz'
        records,path,workload=sample(dataset,n,packaged)
        job=dict(output=str(folder),arm=arm,dataset=dataset,records_path=str(path),records_fingerprint=records.fingerprint,
            source=dict(sources[dataset]),sources=identity['sources'],runtime=identity['runtime'],fanout=f,cap_mode=cap_mode+('_cold_repeat' if repeat else ''),
            cap=cap,parent_path=None if parent_path is None else str(parent_path),workload_fingerprint=workload['fingerprint'],
            **{k:getattr(args,k) for k in ['parent_budget','post_budget','proposal_limit','bound_limit','fit_limit','trial_limit','leaf_capacity','epsilon','query_count']})
        if args.smoke:
            job.update(parent_budget=min(4,args.parent_budget),post_budget=min(2,args.post_budget),proposal_limit=32,bound_limit=16)
        print(f'START {dataset} N={n} F={f} cap={cap_mode}:{cap} arm={arm}',flush=True)
        event=launch(job,args.time_budget-consumed(),args.case_timeout,args.max_rss_gb)
        events.append(event)
        interrupted=event['status']=='INTERRUPTED'
        print(f"END {event['status']} {event['elapsed_seconds']:.2f}s",flush=True)
        checkpoint('RUNNING' if not interrupted else 'INTERRUPTED')
        return complete(folder),folder/'result.json.gz'
    def core(dataset,n,f,mode,cap,packaged=False,repeat=False):
        parent,path=run(dataset,n,f,mode,cap,'E0',packaged=packaged,repeat=repeat)
        if parent is None or parent['status']!='COMPLETE':
            return None,None,None
        exact,epath=run(dataset,n,f,mode,cap,'E+',path,packaged,repeat)
        learned,lpath=run(dataset,n,f,mode,cap,'L+',path,packaged,repeat)
        return exact,learned,(path,epath,lpath)
    for dataset in args.datasets:
        exact,learned,paths=core(dataset,8,16,'preflight',args.wide_cap,True)
        if exact is None or learned is None:
            checkpoint('PREFLIGHT_INCOMPLETE')
            return 1
    if args.smoke:
        checkpoint('COMPLETE')
        return 0
    references={}
    for dataset in args.datasets:
        exact,learned,paths=core(dataset,4000,128,'wide',args.wide_cap)
        if exact and learned:
            references[dataset]=exact['selected']['peak_qubits']
            run(dataset,4000,128,'wide',args.wide_cap,'A1')
            run(dataset,4000,128,'wide',args.wide_cap,'L-abs',paths[0])
            if learned['selected']['learned_nodes']:
                run(dataset,4000,128,'wide',args.wide_cap,'L-remove',paths[2])
            run(dataset,4000,128,'wide',args.wide_cap,'Flat')
    write_json(output/'q_reference.json',references)
    for mode,multiplier in [('strict',1),('plus25',1.25),('plus10',1.10)]:
        for dataset in args.datasets:
            if dataset in references:
                core(dataset,4000,128,mode,math.floor(references[dataset]*multiplier))
    for dataset in args.datasets:
        exact,learned,paths=core(dataset,1000,16,'wide',args.wide_cap)
        run(dataset,1000,16,'wide',args.wide_cap,'A1')
    if args.datasets:
        core(args.datasets[0],1000,16,'wide',args.wide_cap,repeat=True)
    for n in args.sizes:
        for dataset in args.datasets:
            if consumed()>=args.time_budget or interrupted:
                break
            exact,learned,paths=core(dataset,n,128,'wide',args.wide_cap)
            if exact and learned:
                core(dataset,n,128,'strict',exact['selected']['peak_qubits'])
    checkpoint('INTERRUPTED' if interrupted else 'COMPLETE_WITH_LIMITS' if consumed()>=args.time_budget else 'COMPLETE')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
