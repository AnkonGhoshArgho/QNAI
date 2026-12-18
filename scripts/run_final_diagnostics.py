import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys
import threading
import time

from qnai.crossover import make_workload,source_hashes
from qnai.final_model import FinalSnapshot,FinalPredictor,digest
from qnai.final_resources import FinalResourceModel,full_evaluate
from qnai.final_search import read_json,write_json
from qnai.final_study import launch,complete,rss,summarize
from qnai.final_validation import validate_workload
from qnai.profile_cache import circuit_runtime


def equivalent_worker(path):
    job=read_json(path)
    output=Path(job['output'])
    assert job['sources']==source_hashes() and job['runtime']==circuit_runtime()
    parent=read_json(job['parent_path'])
    local=FinalSnapshot.from_dict(parent['snapshot'])
    models=[]
    for prefix,model in local.models:
        if model.coordinate=='local':
            raw=model.predictor
            translated=replace(raw,B=raw.B-raw.A*model.base,owned=tuple(t+model.base for t in raw.owned))
            model=FinalPredictor('absolute',0,translated)
        models.append((prefix,model))
    absolute=replace(local,models=tuple(models))
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(.5):
            write_json(output/'heartbeat.json',dict(peak_rss_bytes=rss()))
    thread=threading.Thread(target=heartbeat,daemon=True)
    thread.start()
    started=time.perf_counter()
    model=FinalResourceModel(absolute.records,absolute.config.epsilon)
    bounds=model.analyze(absolute)
    actual=full_evaluate(absolute)
    model.validate(bounds,actual)
    validation=validate_workload(absolute,make_workload(absolute.records,64,43))
    selected=dict(actual,candidate_id=absolute.circuit_id,learned_nodes=len(absolute.models),tree_height=absolute.height,status='FEASIBLE')
    result=dict(status='COMPLETE',arm='L-equivalent-absolute',dataset=job['dataset'],records=absolute.records.n,fanout=job['fanout'],
        cap=job['cap'],cap_mode=job['cap_mode'],source=job['source'],source_identity=digest(job['sources']),runtime=job['runtime'],
        snapshot=absolute.to_dict(),selected=selected,evaluations=1,parent_charged_evaluations=0,resource_model=model.report(),
        workload_fingerprint=job['workload_fingerprint'],sample_fingerprint=absolute.records.fingerprint,
        epsilon=absolute.config.epsilon,query_count=64,key_width=absolute.records.key_width,payload_width=32,
        query_validation=validation,reference_local_candidate=parent['selected'],
        comparison='Same frozen topology, predictions, raw fractional precisions and errors; only coordinate representation/intercept translation changes',
        hardware_throughput=None,worker_seconds=time.perf_counter()-started,worker_rss_high_water_bytes=rss(),
        cold_process=True,cold_cache=True,rss_scope='Worker process ru_maxrss at result serialization')
    write_json(output/'result.json.gz',result)
    write_json(output/'worker_finished.json',dict(status='COMPLETE',peak_rss_bytes=rss()))
    stop.set()
    thread.join(timeout=1)


def equivalent_launch(job,remaining,timeout,rss_gb):
    output=Path(job['output'])
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'job.json',job)
    started=time.monotonic()
    maximum=0
    reason=None
    with (output/'worker_000.log').open('w') as stream:
        process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(output/'job.json')],stdout=stream,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic()-started>=min(remaining,timeout):
                    reason='TIME_LIMIT'
                    break
                heartbeat=output/'heartbeat.json'
                if heartbeat.exists():
                    maximum=max(maximum,read_json(heartbeat)['peak_rss_bytes'])
                    if maximum>rss_gb*1024**3:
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
    path=output/'result.json.gz'
    event=dict(status=reason or ('COMPLETE' if process.returncode==0 and path.exists() else 'FAILED'),exit_code=process.returncode,
        elapsed_seconds=time.monotonic()-started,observed_rss_high_water_bytes=maximum,arm=job['arm'],job_id=digest(job),output=str(output),
        result_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
    write_json(output/'worker_status.json',event)
    write_json(output/'attempt_000.json',event)
    return event


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--study',type=Path)
    parser.add_argument('--allowance',type=float,default=5244)
    args=parser.parse_args()
    if args.worker:
        equivalent_worker(args.worker)
        return
    study=args.study.resolve()
    manifest=read_json(study/'manifest.json')
    assert manifest['sources']==source_hashes() and manifest['runtime']==circuit_runtime()
    campaign=read_json(study/'campaign.json')
    events=campaign['attempts']
    plan=dict(scope='Post-selection 4K diagnostics, outside primary E+/L+ budgets; all attempts charged to the existing cumulative allowance',
        methods=['absolute regression on shared E0','fixed E0 topology learning','optimized exact removal on best evaluated local topology','equivalent absolute representation of frozen local predictions'],
        maximum_allowance=args.allowance,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(study/'diagnostic_plan.json',plan)
    for dataset in ['books','facebook']:
        wide=study/'cases'/dataset/'4000_128/wide'
        base=read_json(wide/'L+'/'job.json')
        audit=read_json(wide/'L+/search/audit.json.gz')
        learned=[row for row in audit['rows'] if row.get('learned_nodes',0)>0 and row.get('evaluation_status')=='COMPLETE_CIRCUIT_COSTED' and row.get('details',{}).get('coordinate')=='local']
        best=min(learned,key=lambda row:(row['objective_native_gates'],row['peak_qubits'],row['candidate_id']))
        snapshot=read_json(wide/'L+/search/snapshots'/(best['candidate_id']+'.json.gz'))
        parent_path=study/'diagnostic_inputs'/(dataset+'_best_local.json.gz')
        write_json(parent_path,dict(snapshot=snapshot,selected=best))
        for mode,arm,extra,parent in [('wide_regression','L-abs',dict(fit_method='regression'),wide/'E0/result.json.gz'),
            ('wide_fixed','L-fixed',{},wide/'E0/result.json.gz'),
            ('wide_remove_best_local','L-remove',{},parent_path),
            ('wide_equivalent_absolute','L-equivalent-absolute',{},parent_path)]:
            output=study/'cases'/dataset/'4000_128'/mode/arm
            if complete(output) is not None:
                continue
            remaining=args.allowance-sum(row['elapsed_seconds'] for row in events)
            if remaining<=0:
                break
            job=dict(base,output=str(output),arm=arm,cap_mode=mode,parent_path=str(parent),**extra)
            print('START diagnostic',dataset,mode,flush=True)
            event=(equivalent_launch(job,remaining,300,4) if arm=='L-equivalent-absolute' else launch(job,remaining,300,4))
            events.append(event)
            campaign.update(attempts=events,cumulative_guarded_seconds=sum(row['elapsed_seconds'] for row in events),
                status='COMPLETE_WITH_LIMITS',stop_reason='Last fully affordable both-dataset wide/strict scaling block was 32K; 64K remains incomplete',diagnostics=plan)
            write_json(study/'campaign.json',campaign)
            summarize(study)
            print('END diagnostic',event['status'],round(event['elapsed_seconds'],2),flush=True)


if __name__=='__main__':
    main()
