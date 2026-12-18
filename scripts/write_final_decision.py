import argparse
from pathlib import Path

from qnai.final_search import read_json


def write(evidence,validation,target):
    evidence=Path(evidence)
    summary=read_json(evidence/'summary.json')
    coverage=read_json(evidence/'coverage.json')
    audit=read_json(evidence/'audit.json')
    campaign=read_json(evidence/'campaign.json')
    proof=read_json(validation)
    assert audit['status']=='PASS' and proof['tests']['exit_code']==0
    complete=summary['comparisons']
    learned_wins=[]
    for row in complete:
        selected=next(r for r in summary['rows'] if all(r[k]==row[k] for k in ['dataset','records','fanout','cap_mode']) and r['arm']=='L+')
        if row['gate_ratio']<1 and selected['learned_nodes']:
            learned_wins.append(row)
    confirmed=[]
    for dataset in ['books','facebook']:
        sizes=sorted(row['records'] for row in learned_wins if row['dataset']==dataset and row['fanout']==128 and row['cap_mode']=='strict')
        confirmed.extend((dataset,n,2*n) for n in sizes if 2*n in sizes)
    lines=['# Final architecture decision','',
        '**Freeze the validated exact-first backend, with certified learning available only under an explicit additional budget.** '
        'This is an architecture freeze under the documented static query contract, not a claim of globally optimal search '
        'or publication readiness. Exact correctness and coherent execution are established within the pinned backend '
        'scope by the component arguments, compiler-bound certificates and executable validation.', '',
        '## Implementation verdict','',
        '| Component | Verdict |','|---|---|',
        '| Ownership-aware exact bounds and guard/sentinel semantics | Enabled and validated |',
        '| Constant/pivot and generic bounded-binary competitors | Enabled; actual complete costs choose |',
        '| Narrow local ranks with widened global copy-out | Enabled; wide control retained |',
        '| Coherent local-coordinate affine backend | Enabled as an opt-in arithmetic choice; not offline-only fitting |',
        '| Exact integer coefficient/error certification | Enabled; positive varying models and full owned-domain checks |',
        '| Canonical physical stages, source pins and allocator replay | Enabled in the versioned final certificate |',
        '| Shared exact parent and equal post-parent budgets | Implemented and checked in completed groups |',
        '| Uniform coherent inclusive range result | Inherited phase-correct compact preparation; full-state epsilon qualification |',
        '| Narrow/wide two-cohort execution | Disabled; controlled dual-circuit implementation/cost proof was not developed |',
        '| Alternative memory backends | Legacy interfaces preserved; not certified by the new final backend |',
        '| Hardware latency/throughput and physical qubits | Not measured or inferred |','',
        'No mandatory query/kernel correctness failure remains in the reported final test run. Exact arithmetic scratch '
        'is cleaned exactly; retained approximate preparation controls are covered by the inherited full-state error bound. '
        'Certificates are executable/manual mathematical arguments for a frozen compiler, not proof-assistant artifacts.', '',
        '## Finite experimental decisions','',
        '| Dataset | Records | Maximum fanout | Cap policy | L+/E+ gates | L+/E+ qubits | Decision |',
        '|---|---:|---:|---|---:|---:|---|']
    for row in complete:
        if row['cap_mode']=='preflight' or 'cold_repeat' in row['cap_mode']:
            continue
        lines.append(f"| {row['dataset'].title()} | {row['records']:,} | {row['fanout']} | {row['cap_mode']} | {row['gate_ratio']:.4f} | {row['qubit_ratio']:.4f} | {row['decision']} |")
    lines += ['',
        f"There are {len(learned_wins)} completed learned-containing gate wins under the tested caps. "
        f"There are {len(confirmed)} confirmed strict-cap doubled-size crossover pairs. "
        'A fallback ratio of one means L+ retained exact, not that an actual learned circuit became free. '
        'The complete point/range costs and evaluated nonwinning learned alternatives are in results.md.', '',
        'The 4K exact repair materially changes the interpretation of the historical pilot: the independently tuned '
        'ownership-aware exact competitor can be substantially stronger than the old full-local-window comparator. '
        'Normalization can reduce learned arithmetic costs without making the learned configuration the best complete index. '
        'Any selected learned win would require optimized same-topology model-removal attribution before being credited '
        'specifically to learning. No such attribution is inferred from a shallower tree or model count.', '',
        '## What the evidence does and does not settle','',
        'The primary policy compares E+ and L+ after an identical charged exact parent, under equal maximum full-evaluation '
        'budgets and fresh cap-specific searches. The finite generator, bounded beam, fit trials and shared-width choices '
        'do not enumerate all possible variable-fanout layouts or prove optimal precision. Cases without a learned winner '
        'are a result for this implemented compiler/memory/search policy, not an impossibility theorem for learned indexes.', '',
        'Common-width outliers, base descriptors, coherent key selection and correction cleanup are all charged. '
        'The optional two-cohort strategy remains disabled. Fresh regression-only, fixed-topology, optimized model-removal and equivalent-coordinate diagnostics were completed separately from the primary budgets. '
        'Original regression and previous builders remain available, but historical outcomes are not relabeled as new results. '
        'No reproduced external Quantum B+ Tree implementation under the same query and native-memory contract exists here. '
        'There is no field-first novelty, dynamic-update, universal advantage or conference-acceptance claim.', '',
        f"Final-campaign guarded attempts consumed {campaign['cumulative_guarded_seconds']:.2f} seconds; "
        'the separately archived preliminary campaign consumed 155.53 seconds. Failed/interrupted attempts remain charged. '
        'Controller/export/test work is separate from guarded benchmark worker time. Host construction and RSS are not '
        'quantum execution measurements. See host_scope_notes.json for the small analyst-side timing overlap.', '',
        '## Incomplete or unattempted arms','']
    missing=[row for row in coverage['rows'] if row['status']!='COMPLETE']
    if missing:
        lines += ['| Case | Status |','|---|---|']
        lines += [f"| {row['case']} | {row['status']} |" for row in missing]
    else:
        lines += ['All predeclared mandatory/scaling arm entries in coverage.json completed.']
    lines += ['',
        'A missing matched group is INCONCLUSIVE/RESOURCE-BLOCKED, not a learned win or an exact performance measurement. '
        'Absence of larger completed sizes forbids extrapolation to millions of records. Even a complete bounded curve '
        'does not establish all future sizes or hardware speed.', '',
        '## Freeze policy and readiness','',
        'Use the best independently validated feasible exact layout by default. Enable learned refinement only with an '
        'explicit search budget, preserve the exact parent, and accept a candidate only after full query/resource validation '
        'under the requested cap. Unknown bounds never certify a win. A production portfolio must pay both searches; '
        'research sharing of parent execution does not make construction free.', '',
        'The implementation is suitable for a frozen, reproducible research architecture within this scope. '
        'The current evidence does not establish broad learned-index superiority or publication readiness. '
        'The final decision is to close this architecture cycle with an exact-first/conditional-learning system, '
        'rather than infer a benefit from unrun experiments.']
    Path(target).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    write(args.evidence,args.validation,args.output)
