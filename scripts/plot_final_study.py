import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/qnai-final-matplotlib')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from qnai.final_search import read_json,write_json


def save_figure(fig,path):
    fig.savefig(path,bbox_inches='tight')
    if path.suffix=='.svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def plot(evidence,output):
    evidence,output=Path(evidence),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    summary=read_json(evidence/'summary.json')
    diagnostic=read_json(evidence/'diagnostics.json')
    rows=summary['rows']
    selected={(r['dataset'],r['records'],r['fanout'],r['cap_mode'],r['arm']):r for r in rows}
    learned={}
    for row in diagnostic['rows']:
        if row['records']==4000 and row['fanout']==128 and row['cap_mode']=='wide' and row['arm']=='L+':
            learned[row['dataset']]=row['best_fully_evaluated_learned'].get('local')
    colors=['#3572A5','#D97706','#4D9469']
    datasets=[d for d in ['books','facebook'] if (d,4000,128,'wide','E+') in selected and (d,4000,128,'wide','L+') in selected]
    if datasets:
        fig,axes=plt.subplots(1,2,figsize=(9,3.5))
        positions=np.arange(len(datasets))
        for axis,field,label in zip(axes,['gates','qubits'],['Combined native gates (millions)','Circuit logical qubits']):
            for j,(arm,legend) in enumerate([('E+','E+ exact'),('L+','L+ selected'),('local','Best evaluated local candidate')]):
                values=[]
                for dataset in datasets:
                    row=learned.get(dataset) if arm=='local' else selected[(dataset,4000,128,'wide',arm)]
                    values.append(np.nan if row is None else row[field]/(1e6 if field=='gates' else 1))
                axis.bar(positions+(j-1)*.24,values,.22,label=legend,color=colors[j])
            axis.set_xticks(positions,[d.title() for d in datasets])
            axis.set_ylabel(label)
            axis.spines[['top','right']].set_visible(False)
            axis.grid(axis='y',alpha=.15)
            axis.set_axisbelow(True)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,0,1,.90))
        for suffix in ['svg','pdf']:
            save_figure(fig,output/('resources_4k.'+suffix))
        plt.close(fig)
    figures=[]
    for cap_mode in ['wide','strict']:
        fig,axes=plt.subplots(1,2,figsize=(9,3.2))
        visible=False
        for dataset,color in zip(['books','facebook'],['#3572A5','#D97706']):
            data=sorted([r for r in summary['comparisons'] if r['dataset']==dataset and r['fanout']==128 and r['cap_mode']==cap_mode],key=lambda r:r['records'])
            if not data:
                continue
            visible=True
            for axis,field,ylabel in zip(axes,['gate_ratio','qubit_ratio'],['L+ / E+ native gates','L+ / E+ logical qubits']):
                axis.plot([r['records'] for r in data],[r[field] for r in data],marker='o',color=color,label=dataset.title())
                axis.axhline(1,color='#777777',linewidth=.8,linestyle='--')
                axis.set_xscale('log',base=2)
                axis.set_xticks([r['records'] for r in data],[f"{r['records']//1000}K" for r in data])
                axis.set_xlabel('Records, fixed maximum fanout 128')
                axis.set_ylabel(ylabel)
                axis.spines[['top','right']].set_visible(False)
                axis.grid(alpha=.15)
        if visible:
            axes[0].legend(frameon=False)
            fig.tight_layout()
            for suffix in ['svg','pdf']:
                save_figure(fig,output/(f'ratios_{cap_mode}.'+suffix))
            figures.append(cap_mode)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.2))
    visible=False
    for dataset,color in zip(['books','facebook'],['#3572A5','#D97706']):
        data=[]
        for row in diagnostic['rows']:
            if row['dataset']!=dataset or row['fanout']!=128 or row['cap_mode']!='wide' or row['arm']!='L+':
                continue
            local=row['best_fully_evaluated_learned'].get('local')
            exact=selected.get((dataset,row['records'],128,'wide','E+'))
            if local is not None and exact is not None and local['status']=='FEASIBLE':
                data.append((row['records'],local['gates']/exact['gates'],local['qubits']/exact['qubits']))
        data.sort()
        if data:
            visible=True
            for axis,index,ylabel in zip(axes,[1,2],['Best evaluated local / E+ gates','Best evaluated local / E+ qubits']):
                axis.plot([r[0] for r in data],[r[index] for r in data],marker='o',color=color,label=dataset.title())
                axis.axhline(1,color='#777777',linewidth=.8,linestyle='--')
                axis.set_xscale('log',base=2)
                axis.set_xticks([r[0] for r in data],[f'{r[0]//1000}K' for r in data])
                axis.set_xlabel('Records, fixed maximum fanout 128')
                axis.set_ylabel(ylabel)
                axis.spines[['top','right']].set_visible(False)
                axis.grid(alpha=.15)
    if visible:
        axes[0].legend(frameon=False)
        fig.tight_layout()
        for suffix in ['svg','pdf']:
            save_figure(fig,output/(f'learned_candidates.{suffix}'))
    plt.close(fig)
    write_json(output/'figure_data.json',dict(summary=summary,local_candidates=learned,
        captions=dict(resources_4k='4K/F128, wide cap. L+ may retain its exact parent. Local bars are nonwinning diagnostic candidates, not selected winners.',
                      ratios='Completed matched sizes only, fixed F128. A ratio of one can mean exact fallback. Lines join sampled sizes; missing cases imply no result.'),
        plotting_source=str(Path(__file__).name),matplotlib_version=matplotlib.__version__,numpy_version=np.__version__,
        plotting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((evidence/name).read_bytes()).hexdigest() for name in ['summary.json','diagnostics.json']}))
    print('Generated 4K resources and completed fixed-fanout ratios:',figures)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    plot(args.evidence,args.output)
