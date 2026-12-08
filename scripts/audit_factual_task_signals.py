#!/usr/bin/env python3
"""Read-only cache-bound evaluation of vehicle sampled first-hit views and
motion speed proxies; plus scene shared mode gap stratified by public relevance.
No extra raw label claim. The underlying cache uses nominal model query time;
speed view uses actual sample times only when available.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import random
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import iter_cache_rows,cache_metadata,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.factual_event_views import start_support,start_mode_mass,speed_views
from rampd_core.learning.masked_losses import weak_motion_targets,public_query_relevance
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds

@torch.no_grad()
def run(cache,fit,out,device='cpu'):
    _,summary,_=cache_metadata(cache);r=json.loads((fit/'training_report.json').read_text())
    if r['cache_summary_sha256']!=file_sha(cache/'summary.json') or r['cache_manifest_sha256']!=summary['manifest_sha256']:raise ValueError('cache/checkpoint binding')
    model,bind=load_factual_only(fit);model.to(device);counts=Counter();scores=Counter();mass=[];baseline=[];supports=[];examples=[];visual={};visual_counts=Counter();rng=random.Random(811)
    for split,row in iter_cache_rows(cache):
        b=collate([row]);b={k:({n:v.to(device) for n,v in x.items()} if isinstance(x,dict) else x.to(device)) for k,x in b.items()};i,y,v=b['inputs'],b['target'],b['valid']
        a,c=start_support(i,y,v);complete=v.all(-1);old,om=weak_motion_targets(i,y,v);known=(a.sum(-1)==1);nohit=a[...,0]&~a[...,1:].any(-1);hit=~a[...,0]
        for name,z in [('vehicle_low_speed',c),('exact_first_bin',c&known),('known_hit',c&hit),('known_no_hit',c&nohit),('ambiguous_horizon',c&~(nohit|hit)),('all_unknown',c&a.all(-1)),('complete',c&complete),('legacy_nonvehicle_start',om[...,0]&~(i['category'][...,0]==1)),('legacy_nonvehicle_deceleration',om[...,1]&~(i['category'][...,0]==1))]:counts[split+':'+name]+=int(z.sum())
        # With same cohort, full valid window and same sampled values, must agree.
        if (c&complete&(~om[...,0]|(old[...,0]!=hit))).any():raise ValueError('full-window start mismatch')
        if 'actual_dt' in row['targets']:
            s=speed_views(i,y,v,torch.tensor([row['targets']['actual_dt']],device=device,dtype=y.dtype));m=s['mask'];d=s['chord_drop']!=s['polyline_drop'];counts[split+':speed_comparable']+=int(m.sum());counts[split+':chord_vs_polyline_disagree']+=int((m&d).sum());counts[split+':chord_drop']+=int((m&s['chord_drop']).sum());counts[split+':polyline_drop']+=int((m&s['polyline_drop']).sum())
            for j in (m&d)[0].nonzero().flatten().tolist():
                if len(examples)<100:examples.append(dict(split=split,scenario_id=row['scenario_id'],actor_id=row['actor_ids'][j],chord=float(s['chord'][0,j]),polyline=float(s['polyline'][0,j]),initial=float(s['initial'][0,j])))
        else:counts[split+':missing_actual_clock_scenes']+=1
        if split!='validation':continue
        p=model(i,b['candidate']);q=start_mode_mass(p,i);cv=start_mode_mass(dict(xy=b['cv'][:,None],logits=torch.zeros((1,1),device=device)),i);mass.extend(q[c].cpu().tolist());baseline.extend(cv[c].cpu().tolist());supports.extend(a[c].cpu().tolist())
        # Seeded reservoir: one actual validation example per observed class,
        # including ambiguous windows. No selection on model quality.
        for j in c[0].nonzero().flatten().tolist():
            cls='known_hit' if bool(hit[0,j]) else 'known_no_hit' if bool(nohit[0,j]) else 'ambiguous'
            visual_counts[cls]+=1
            if rng.randrange(visual_counts[cls])==0:
                cur=i['history'][0,j,-1,:2];dist=(y[0,j]-cur).norm(dim=-1);mask=v[0,j];visual[cls]=dict(scenario_id=row['scenario_id'],actor_id=row['actor_ids'][j],dt=row['targets'].get('actual_dt',row['inputs']['forecast_dt']),distance=[float(z) if bool(m) else None for z,m in zip(dist,mask)],allowed=a[0,j].cpu().tolist(),mode_mass=q[0,j].cpu().tolist(),cv_mass=cv[0,j].cpu().tolist())
        # Use one selected scene mode for every cohort, not per actor oracle.
        xy=p['xy'];e=(torch.where(v[:,None,:,:,None],xy,0)-torch.where(v[...,None],y,0)[:,None]).norm(dim=-1);top=p['logits'].argmax(-1);best=e.sum((2,3)).argmin(-1);rel=public_query_relevance(i,b['candidate']);
        for name,m in [('all',v),('near_proxy',v&(rel>=.5)[...,None]),('far_proxy',v&(rel<.5)[...,None])]:
            n=int(m.sum());scores[name+':knots']+=n;scores[name+':top_sum']+=float((e[0,top[0]]*m[0]).sum());scores[name+':joint_oracle_sum']+=float((e[0,best[0]]*m[0]).sum())
    metrics=None
    if mass:metrics=dict(model=distribution_review(mass,supports),CV=distribution_review(baseline,supports),paired_brier=paired_brier_delta_bounds(mass,baseline,supports))
    result=dict(scope='FACTUAL_VEHICLE_MOTION_PROXY_REVIEW_NOT_CAUSAL_TASK_TRUTH',cache_summary_sha256=file_sha(cache/'summary.json'),model_binding=bind,counts=dict(counts),start_distribution=metrics,mode_gap={name:dict(knots=scores[name+':knots'],top1_ADE_m=scores[name+':top_sum']/scores[name+':knots'] if scores[name+':knots'] else None,global_joint_oracle_ADE_m=scores[name+':joint_oracle_sum']/scores[name+':knots'] if scores[name+':knots'] else None) for name in ('all','near_proxy','far_proxy')},speed_disagreement_examples=examples,training_allowed=False,formal_sc=False,online_allowed=False)
    out.mkdir(parents=True,exist_ok=False)
    if visual:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,ax=plt.subplots(len(visual),2,figsize=(11,3.5*len(visual)),squeeze=False,layout='constrained')
        for row,(name,z) in enumerate(sorted(visual.items())):
            x=np.array(z['dt']);ax[row,0].plot(x,[np.nan if v is None else v for v in z['distance']],'.-',label='observed displacement');ax[row,0].axhline(.5,ls=':',color='tab:orange');ax[row,0].set(xlabel='Recorded or declared sample time (s)',ylabel='Displacement (m)',title=f'{name}: {z["scenario_id"]}, actor {z["actor_id"]}')
            a=ax[row,1];bins=np.arange(len(z['allowed']));a.bar(bins,z['mode_mass'],label='model mode vote');a.plot(bins,z['cv_mass'],'o',ms=3,label='CV mode vote');a.scatter(bins[np.array(z['allowed'])],np.zeros(sum(z['allowed']))+.02,marker='x',color='tab:orange',label='allowed first-hit bin');a.set(xlabel='First sampled hit bin (0=no hit by H)',ylabel='Mode vote',ylim=(0,1.05));a.legend(fontsize=7)
        fig.savefig(out/'start_views.png',dpi=140);plt.close(fig)
    result['visual_samples']=visual;result['visual_selection']='SEEDED_RESERVOIR_ONE_PER_VALIDATION_IDENTIFICATION_CLASS'
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args();print(json.dumps(run(a.cache,a.fit,a.output,a.device),indent=2))
