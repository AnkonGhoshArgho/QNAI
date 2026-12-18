import argparse
import gzip
import json
from pathlib import Path

from qnai.final_search import read_json
from analyze_provable_study import restore_rows


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])


def write(evidence,target):
    evidence,target=Path(evidence),Path(target)
    summary=read_json(evidence/'summary.json')
    provenance=read_json(evidence/'provenance.json')
    diagnostics=read_json(evidence/'diagnostics.json')
    identifiers=read_json(evidence/'identifiers.json.gz')
    raw=[json.loads(line) for line in gzip.decompress((evidence/'case_details.jsonl.gz').read_bytes()).splitlines()]
    details=restore_rows(raw,identifiers)
    reports=[r['result'] for r in details if r['result'] is not None]
    bykey={(r['dataset'],r['records'],r['fanout'],r['cap_mode'],r['arm']):r for r in reports}
    launch_times={(r['result']['dataset'],r['result']['records'],r['result']['fanout'],r['result']['cap_mode'],r['result']['arm']):r['worker_status']['elapsed_seconds'] for r in details if r['result'] is not None}
    lines=['# Final bounded results','',
        'These are fresh final-backend logical resource counts on checksum-verified SOSD subsets. '
        'Application source is b092807, with the full source/runtime identity in `evidence/campaign_execution.json`. '
        'Legacy pilot tables are historical and are not pooled here. The objective J counts one complete point '
        'plus one complete inclusive range circuit. Q is the larger circuit width, not physical error-corrected qubits.',
        '', '## Primary 4K/F128 comparisons','',
        'Each E+/L+ arm charges its common exact parent (at most 16 full evaluations) plus at most eight additional '
        'full evaluations. All phases retain exact fallback. Wide cap is 100,000 logical wires. '
        'Strict and relaxed caps are rebuilt from fresh wide E+ Q_ref, using floor multipliers 1, 1.25 and 1.10.', '']
    primary=[]
    for r in summary['comparisons']:
        if r['records']!=4000 or r['fanout']!=128:
            continue
        e=bykey[(r['dataset'],4000,128,r['cap_mode'],'E+')]
        l=bykey[(r['dataset'],4000,128,r['cap_mode'],'L+')]
        es,ls=e['selected'],l['selected']
        primary.append([r['dataset'].title(),r['cap_mode'],e['cap'],f"{es['objective_native_gates']:,}",es['peak_qubits'],f"{ls['objective_native_gates']:,}",ls['peak_qubits'],ls['learned_nodes'],f"{r['gate_ratio']:.4f}",f"{r['qubit_ratio']:.4f}"])
    lines += [table(['Dataset','Cap mode','Cap','E+ J','E+ Q','L+ J','L+ Q','Selected learned nodes','J ratio L+/E+','Q ratio L+/E+'],primary),'',
        'A ratio of one with zero selected learned nodes means the mixed policy retained an exact configuration. '
        'It is not evidence that a learned circuit has identical cost. No hardware throughput is inferred.','',
        '## Per-operation accounting at 4K wide','']
    ops=[]
    for dataset in ['books','facebook']:
        for arm in ['E+','L+']:
            r=bykey.get((dataset,4000,128,'wide',arm))
            if r is None:
                continue
            for op,v in r['selected']['operations'].items():
                hist=v['native_operations']
                ops.append([dataset.title(),arm,op,f"{v['native_gates']:,}",f"{v['logical_gates']:,}",hist.get('t',0),hist.get('tdg',0),hist.get('t',0)+hist.get('tdg',0),v['peak_qubits'],v['peak_live_qubits']])
    lines += [table(['Dataset','Arm','Operation','Native gates','Logical gates','T','T-adjoint','T total','Circuit width','Peak live'],ops),'',
        'Counts use Pauli-X, Hadamard, phase and inverse phase, T and inverse T, and controlled-NOT gates. '
        'The exact seven-T Toffoli decomposition is unchanged. Stage integers have no synthesis '
        'error. Range-state approximation and native rotation synthesis share epsilon=1e-10; each evaluated circuit '
        'checks the sum of their certified bounds. Full per-operation histograms, error bounds, component ledgers '
        'and reference checks are in `evidence/pilot/case_details.jsonl.gz`. Depth and T-depth for these large '
        'resource circuits were not computed. Small expanded/native depth parity is tested separately.','',
        '## Learned diagnostics and normalization','']
    learned=[]
    for row in diagnostics['rows']:
        if row['records']==4000 and row['fanout']==128 and row['cap_mode']=='wide' and row['arm']=='L+':
            exact=bykey[(row['dataset'],4000,128,'wide','E+')]['selected']
            for coordinate,value in row['best_fully_evaluated_learned'].items():
                learned.append([row['dataset'].title(),coordinate,f"{value['gates']:,}",value['qubits'],value['learned_nodes'],value['height'],f"{value['gates']/exact['objective_native_gates']:.4f}",value['status']])
    lines += [table(['Dataset','Coordinates','Best evaluated learned J','Q','Models','Height','J / E+','Status'],learned),'',
        'These are candidates evaluated inside L+, not selected winners or extra free search results. '
        'They can improve relative to another learned representation while still losing to exact. '
        'The local and absolute fitters may choose different coefficients/precision; that comparison includes '
        'fitting and coordinate effects and is not an isolated arithmetic-only causal experiment. '
        'The separate L-abs arm has an equal post-parent budget. A winning learned configuration would additionally '
        'require optimized same-topology model-removal attribution.','',
        '## Controls and exact topology','']
    removals=[]
    for row in diagnostics['rows']:
        if row['records']==4000 and row['fanout']==128 and row['cap_mode']=='wide' and row['arm']=='L+':
            value=row['best_fully_evaluated_learned'].get('local')
            control=None if value is None else value.get('same_topology_fixed_kernel_exact')
            if control is not None:
                removals.append([row['dataset'].title(),f"{control['gates']:,}",control['qubits'],f"{value['gates']:,}",value['qubits']])
    lines[-2:-2]=[table(['Dataset','Fixed-topology exact J','Exact Q','Local learned J','Local Q'],removals),'',
        'These exact counterfactuals were already independently fully evaluated within L+. They remove models under the '
        'same topology, guard and kernel; they are not an extra optimization over every exact kernel alternative. '
        'They show a local effect, while E+ remains the stronger independently tuned comparator.','']
    stage_table=[]
    for row in diagnostics['rows']:
        if row['records']==4000 and row['fanout']==128 and row['cap_mode']=='wide' and row['arm']=='L+':
            for coordinate,value in row['best_fully_evaluated_learned'].items():
                stage=value.get('terminal_stage')
                if stage is None:
                    continue
                fields=dict(stage['fields'])
                stage_table.append([row['dataset'].title(),coordinate,stage['coordinate_width'],stage['fractional'],
                    fields['A'],fields['B'],fields['error_low'],stage['local_rank_width'],sum(fields.values()),
                    stage['rounds'],stage['components']['keys_qrom'],stage['components']['descriptors_qrom'],stage['components']['arithmetic_controls_cleanup']])
    lines[-2:-2]=[table(['Dataset','Coordinates','Coordinate bits','Common f','A bits','Numerator bits','Error bits','Local rank bits','Descriptor bits','Rounds','Key-QROM gates','Descriptor gates','Other stage gates'],stage_table),'',
        'Terminal costs include the stage inverse. The shared width uses the actual maximum, including outliers. '
        'Descriptor/base overhead can outweigh width reductions. Full owned-span medians/p95/max and tiny-leaf '
        'reachable-prediction/error-span diagnostics are in diagnostics.json. These do not turn a tiny threshold-like '
        'predictor into a distinct distribution-learning contribution.','']
    supplementary=[]
    for r in reports:
        if r['records']==4000 and r['cap_mode'] in ['wide_regression','wide_fixed','wide_remove_best_local','wide_equivalent_absolute']:
            value=r['selected']
            supplementary.append([r['dataset'].title(),r['cap_mode'],f"{value['objective_native_gates']:,}",value['peak_qubits'],value['learned_nodes'],r['evaluations']])
    lines[-2:-2]=[table(['Dataset','Supplementary diagnostic','J','Q','Models','Own full calls'],supplementary),'',
        'These post-selection checks are outside primary arm budgets and remain charged to the cumulative allowance. '
        'Regression uses the same exact parent and post-parent limits. Fixed-topology insertion performs no new full '
        'evaluation when only constant/pivot domains are eligible. Model removal independently selects among four exact '
        'guard/kernel alternatives on the best evaluated local topology. Equivalent absolute execution translates '
        'B to B-A*base and preserves every frozen prediction, fractional precision and error certificate. '
        'It isolates representation cost: normalization saves gates in these cases, while its qubit effect differs by dataset. '
        'Neither learned representation beats independently tuned E+.','']
    controls=[]
    for r in reports:
        if r['records']==4000 and r['fanout']==128 and r['cap_mode']=='wide' and r['arm'] in ['A1','E0','E+','L+','L-abs','L-remove','Flat']:
            s=r['selected']
            controls.append([r['dataset'].title(),r['arm'],f"{s['objective_native_gates']:,}",s['peak_qubits'],s.get('tree_height','unknown'),s['learned_nodes'],r['evaluations']])
    lines += [table(['Dataset','Control','J','Q','Height','Learned nodes','Own full calls'],controls),'',
        'A1 is balanced improved exact, E0/E+ tune exact layout, and Flat pays explicit full-table key and record '
        'access. Structural depth is not a cost proxy. Tiny-leaf audits and actual fanout/leaf distributions '
        'are in `evidence/pilot/diagnostics.json`. Width-zero/one domains use constants/pivots without counting '
        'them as learned. See `baseline_audit.md` for the controlled old/new same-topology test.','',
        '## Fixed-fanout scaling and crossover','']
    scaling=[]
    for r in summary['comparisons']:
        if r['fanout']==128 and r['cap_mode'] in ['wide','strict']:
            scaling.append([r['dataset'].title(),r['records'],r['cap_mode'],f"{r['gate_ratio']:.4f}",f"{r['qubit_ratio']:.4f}",r['decision']])
    lines += [table(['Dataset','Records','Cap policy','J ratio L+/E+','Q ratio L+/E+','Finite-group outcome'],scaling),'',
        'Only completed matched fixed-F128 groups appear. The 1K/F16 sanity runs are not size-only neighbors '
        'of F128 results. A strict learned crossover needs a certified nonconstant selected model and a gate win '
        'at two consecutive doubled sizes; a three-size declining ratio is only a trend. No interpolation or '
        'large-scale benefit is established by a missing group. See the predeclared rule in `study_plan.md`.','',
        '## Host costs, validation and incomplete evidence','']
    host=[]
    for r in reports:
        if r['records']==4000 and r['fanout']==128 and r['cap_mode']=='wide' and r['arm'] in ['E0','E+','L+']:
            parent=bykey.get((r['dataset'],4000,128,'wide','E0'))
            own_launch=launch_times[(r['dataset'],4000,128,'wide',r['arm'])]
            parent_launch=launch_times[(r['dataset'],4000,128,'wide','E0')]
            seconds=own_launch+(parent_launch if r['arm']!='E0' and parent else 0)
            host.append([r['dataset'].title(),r['arm'],f"{r['worker_seconds']:.2f}",f"{seconds:.2f}",f"{r['worker_rss_high_water_bytes']/2**20:.1f}",r['evaluations'],r['parent_charged_evaluations'],r.get('fit_trials',0)])
    lines += [table(['Dataset','Arm','Worker body seconds','Charged process seconds','Own RSS MiB','Own full calls','Parent full calls charged','Fit trials'],host),'',
        'Workers are sequential isolated processes. Their source/compiler caches start separately; OS cache '
        'coldness is not asserted. Parent time is added to each post-parent arm for end-to-end construction. '
        'The charged process column sums externally guarded launch-to-exit times for the isolated parent/post-parent phases, '
        'including process imports and final serialization; it is not a measured monolithic process. Worker body time excludes startup. '
        'RSS is process high-water after serialization; the watchdog separately samples its guard. '
        'These host costs include offline circuit construction/counting, not hardware query execution. '
        'Fitting, trial/pair counts, bound/fragment work, full emission and writing timers are recorded; '
        'catalog/source/materialization subtimers not individually measured are not invented.','']
    totals=provenance['totals']
    storage=evidence.parent/'storage_scope.json'
    if storage.exists():
        size=read_json(storage)
        lines += [f"The final study persisted {size['run_artifacts_bytes']:,} host-artifact bytes. "
            f"The lossless export occupies {size['exported_artifacts_bytes']:,} bytes including frozen layouts, "
            'catalogs and full allocation traces. These sizes exclude shared input files and the interpreter. '
            'The exact inventory and exclusions are in `evidence/storage_scope.json`.', '']
    lines += [f"The export contains {totals.get('analyzed_predictions',0):,} analyzed candidate predictions, "
        f"{totals.get('checked_predictions',0):,} independently full-count checked predictions, "
        f"{totals.get('unevaluated_predictions',0):,} not fully evaluated predictions and zero observed false supported bounds. "
        'The unevaluated group is not described as empirically checked. Counts include partial-worker audits when present.', '',
        f"Guarded final-campaign attempts total {provenance['cumulative_attempt_seconds']:.2f} seconds. "
        'The separate preliminary campaign consumed 155.53 seconds and remains charged against the cumulative allowance. '
        'Attempt/status records include incomplete/timeout outcomes. No missing arm is assigned a result.', '']
    incomplete=[r for r in details if r['result'] is None]
    if incomplete:
        lines += [table(['Case','Status','Reason scope'],[[r['case'],r['worker_status']['status'],'No completed matched result'] for r in incomplete]),'']
    lines += ['![4K logical resources](figures/resources_4k.svg)','',
        '4K wide resources. Diagnostic local candidates are not selected winners.','',
        '![Wide-cap fixed-fanout ratios](figures/ratios_wide.svg)','',
        'Completed fixed-F128 wide groups. Lines connect sampled sizes.','',
        '![Evaluated local-model overhead](figures/learned_candidates.svg)','',
        'Best fully evaluated feasible local-model candidates within L+, divided by E+. These are diagnostics, not selected winners.','',
        '![Strict-cap fixed-fanout ratios](figures/ratios_strict.svg)','',
        'Fresh exact-reference cap policy at each completed size.','',
        'All values are traceable to `evidence/pilot/summary.json`, `case_details.jsonl.gz`, '
        '`candidate_audit.jsonl.gz`, `stage_ledgers.jsonl.gz`, `snapshots.jsonl.gz`, `attempts.jsonl.gz` '
        'and their source/artifact hashes in provenance.json. The exporter independently rejects '
        'gate, histogram, allocation and component-sum mismatches.']
    target.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    write(args.evidence,args.output)
