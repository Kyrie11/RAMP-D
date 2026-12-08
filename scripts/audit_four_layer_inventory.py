#!/usr/bin/env python3
"""Audit supplied report evidence separately from raw label replay. No promotion."""
import argparse,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest


def run(first,info,fit,out):
    receipts={}
    def read(root,n):
        p=root/n;d=json.loads(p.read_text());receipts[str(p)]=file_sha(p);return d
    idx=read(first,'index_audit.json');world=read(first,'scoped/world/summary.json');eight=read(first,'scoped/eight/summary.json');task=read(first,'scoped/task/summary.json');common=read(info,'common_factual/summary.json');life=read(info,'lifecycle/summary.json');prefix=read(info,'prefix_viability/summary.json');bridge=read(info,'protocol_task_information/summary.json');f=read(fit,'summary.json')
    tp=first/'scoped/task/labels.jsonl';lp=info/'lifecycle/versions.jsonl';receipts[str(tp)]=file_sha(tp);receipts[str(lp)]=file_sha(lp)
    if task['label_sha256']!=receipts[str(tp)] or prefix['source_sha256']!=receipts[str(tp)] or life['versions_sha256']!=receipts[str(lp)]:raise ValueError('task/lifecycle source binding')
    counts=Counter();family={};bindings=set()
    for line in tp.open():
        r=json.loads(line);split=r['split'];v=r['viability'];mm=r['margin_components'];d=r['fixed_candidate_decision'];k=r['binding']
        if k in bindings or family.setdefault(r['family'],split)!=split or v not in (-1,0,1) or len(mm)!=2 or (v!=1 and (any(x is not None for x in mm) or d is not None)) or r['general_deferral'] is not None or r['formal_sc'] is not False:raise ValueError('task label scope/identity')
        bindings.add(k);counts[split+':rows']+=1;counts[split+':viability:'+str(v)]+=1;counts[split+':margin_components']+=sum(x is not None for x in mm);counts[split+':fixed_candidate_decision']+=int(d is not None);counts[split+':observation_separation']+=int(r['observation_separation'] is not None)
    if counts['training:rows']!=task['train_rows'] or counts['validation:rows']!=task['validation_rows'] or counts['validation:margin_components']!=task['final']['denominators']['margin']:raise ValueError('task denominators')
    for name,h in prefix['weights'].items():
        if file_sha(info/'prefix_viability'/f'{name}.pt')!=h:raise ValueError('prefix checkpoint hash')
    if f['weights_sha256']!=file_sha(fit/'weights.pt') or f['checkpoint_replay_match'] is not True:raise ValueError('response weights binding')
    if common['optimization_steps']!=0 or common['training_allowed'] is not False or common['manifest_sha256']!=canonical_digest(json.loads((info/'common_factual/manifest.json').read_text())):raise ValueError('common evaluation contract')
    pp=info/'common_factual/per_scene.jsonl';receipts[str(pp)]=file_sha(pp);rows=[json.loads(l) for l in pp.open()];ids=[r['scenario_id'] for r in rows]
    if len(rows)!=common['accepted'] or len(set(ids))!=len(ids) or canonical_digest(sorted(ids))!=common['accepted_ids_sha256']:raise ValueError('common roster')
    # Match valid-knot denominators and recompute summary metrics from paired scene rows.
    rng=np.random.default_rng(7);pairs={}
    for policy,reported in common['results_by_policy'].items():
        n=np.array([[m['knots'] for m in r['models_by_policy'][policy]] for r in rows]);x=np.array([[m['top1_ADE_m'] for m in r['models_by_policy'][policy]] for r in rows]);
        if not np.all(n==n[:,:1]) or not np.isfinite(x).all() or not (n>0).all():raise ValueError('comparison denominators')
        w=n[:,0];mean=(x*w[:,None]).sum(0)/w.sum()
        if not np.allclose(mean,[r['top1_ADE_m'] for r in reported],atol=1e-9,rtol=0):raise ValueError('reported ADE mismatch')
        sample=rng.integers(0,len(rows),(2000,len(rows)));ds=x[:,1:]-x[:,:1];boot=(ds[sample]*w[sample][...,None]).sum(1)/w[sample].sum(1)[...,None]
        pairs[policy]=dict(ade_m=mean.tolist(),new_minus_old_m=(mean[1:]-mean[0]).tolist(),paired_scene_bootstrap_95_m=np.quantile(boot,[.025,.975],axis=0).T.tolist(),scope='DESCRIPTIVE_SCENE_RESAMPLING_NOT_INDEPENDENT_LOG_FAMILIES')
    out.mkdir(parents=True,exist_ok=False)
    result=dict(scope='UPLOADED_REPORT_AUDIT_NOT_RAW_LABEL_OR_SAFETY_REPLAY',receipts=receipts,common_pairs=pairs,common_accepted=len(rows),common_requested=common['requested'],common_native=common['native_contract_results'],index=idx,first_world=world,first_eight=eight,first_task=task,task_label_counts=dict(counts),lifecycle=life['paired'],prefix=prefix,bridge={k:bridge[k] for k in ('groups','mixed_window_groups','changed_window_order_mixed_groups','results')},new_response={k:f[k] for k in ('scope','hazard','results','train_episodes','validation_episodes','train_pairs','validation_pairs')},training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained');names=['old 7','new 7','new 17','new 27'];x=np.arange(4)
    for j,(name,v) in enumerate(pairs.items()):ax[0].bar(x+(j-.5)*.28,v['ade_m'],width=.28,label=name)
    ax[0].set(xticks=x,xticklabels=names,ylabel='Top-1 ADE (m)',title='Same 179 accepted WOMD scenes');ax[0].legend(fontsize=8)
    h=f['hazard'];ax[1].bar(list(h),[v['NLL'] for v in h.values()]);ax[1].set(ylabel='At-risk step NLL',title='Declared response: held-out families',yscale='log');ax[1].tick_params(axis='x',rotation=20)
    fig.savefig(out/'inventory.png',dpi=160);plt.close(fig)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--first',type=Path,required=True);p.add_argument('--info',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.first,a.info,a.fit,a.output)
