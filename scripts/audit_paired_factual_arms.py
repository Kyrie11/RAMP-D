#!/usr/bin/env python3
"""Same-cache, same-pass comparison of frozen checkpoints. Logged ego is an
OFFLINE conditioning query, not an available future online. No training/promotion.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import iter_cache_rows,cache_metadata,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.factual_event_views import start_support,start_mode_mass
from rampd_core.learning.masked_losses import public_query_relevance
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds


def known_event_scores(mass,allowed):
    p=np.asarray(mass,float)[:,1:].sum(1);a=np.asarray(allowed,bool);yes=~a[:,0];no=~a[:,1:].any(1);known=yes|no;y=yes[known];v=p[known];n=int(y.sum());ap=None
    if n:
        order=np.argsort(-v,kind='stable');v=v[order];y=y[order];end=np.r_[np.flatnonzero(v[:-1]!=v[1:]),len(v)-1];tp=np.cumsum(y)[end];ap=float(np.sum(np.diff(np.r_[0,tp])/n*tp/(end+1)))
    return dict(known=int(known.sum()),positive=n,AP=ap,positive_brier=float(np.mean((1-p[yes])**2)) if yes.any() else None,negative_brier=float(np.mean(p[no]**2)) if no.any() else None,zero_prediction_known_positive=int((yes&(p==0)).sum()))


def paired_scene_bootstrap(a,b,counts,seed=901,draws=2000):
    a,b,n=map(lambda z:np.asarray(z,float),(a,b,counts));valid=n>0;d=(a-b)[valid];n=n[valid]
    if not len(n):return None
    rng=np.random.default_rng(seed);idx=rng.integers(0,len(n),(draws,len(n)));v=d[idx].sum(1)/n[idx].sum(1)
    return dict(delta=float(d.sum()/n.sum()),scene_bootstrap_95=np.quantile(v,[.025,.975]).tolist(),scenes=len(n),scope='VALIDATION_SCENE_RESAMPLING_NOT_FAMILY_OR_SEED_GENERALIZATION')

@torch.no_grad()
def run(cache,fits,out,device='cpu'):
    if len(fits)<2 or len(set(p.name for p in fits))!=len(fits):raise ValueError('distinct fit directories, base first')
    _,meta,_=cache_metadata(cache);cache_hash=file_sha(cache/'summary.json');models={};bindings={}
    for p in fits:
        r=json.loads((p/'training_report.json').read_text());model,bind=load_factual_only(p)
        if r['cache_summary_sha256']!=cache_hash or bind['cache_manifest_sha256']!=meta['manifest_sha256']:raise ValueError('cache binding')
        models[p.name]=model.to(device);bindings[p.name]=bind
    mass={k:{'hard':[],'soft':[]} for k in models};supports=[];scenes=[];counts=[];near_counts=[];total={k:[] for k in models};near={k:[] for k in models};oracle={k:[] for k in models};clock=[];cv_mass={"hard":[],"soft":[]}
    for split,row in iter_cache_rows(cache):
        if split!='validation':continue
        b=collate([row]);b={k:({n:v.to(device) for n,v in z.items()} if isinstance(z,dict) else z.to(device)) for k,z in b.items()};i,y,v=b['inputs'],b['target'],b['valid'];a,c=start_support(i,y,v);rel=public_query_relevance(i,b['candidate']);m=v&(rel>=.5)[...,None];scenes.append(row['scenario_id']);counts.append(int(v.sum()));near_counts.append(int(m.sum()));supports.extend(a[c].cpu().tolist());
        for typ in ('hard','soft'):cv_mass[typ].extend(start_mode_mass(dict(xy=b['cv'][:,None],logits=torch.zeros((1,1),device=device)),i,soft=typ=='soft')[c].cpu().tolist())
        actual=np.asarray(row['targets']['actual_dt'],float);nominal=np.asarray(row['inputs']['forecast_dt'],float)
        if actual.shape!=nominal.shape or not np.isfinite(actual).all() or np.any(np.diff(actual)<=0) or actual[0]<=0 or np.max(np.abs(actual-nominal))>.02000001:raise ValueError('recorded/query clock mismatch')
        clock.append(float(np.max(np.abs(actual-nominal))))
        for k,model in models.items():
            p=model(i,b['candidate']);err=(torch.where(v[:,None,:,:,None],p['xy'],0)-torch.where(v[...,None],y,0)[:,None]).norm(dim=-1);top=p['logits'].argmax(-1).item();total[k].append(float(err[0,top].sum()));near[k].append(float((err[0,top]*m[0]).sum()));oracle[k].append(float(err.sum((2,3)).min()))
            for typ in ('hard','soft'):mass[k][typ].extend(start_mode_mass(p,i,soft=typ=='soft')[c].cpu().tolist())
    if not supports or len(scenes)!=len(set(scenes)):raise ValueError('empty/duplicate validation')
    base=next(iter(models));results={};a=np.asarray(supports,bool)
    for k in models:
        results[k]=dict(ADE=sum(total[k])/sum(counts),oracle_ADE=sum(oracle[k])/sum(counts),near_ADE=sum(near[k])/sum(near_counts) if sum(near_counts) else None,paired_ADE=paired_scene_bootstrap(total[k],total[base],counts),paired_near=paired_scene_bootstrap(near[k],near[base],near_counts),event={typ:dict(review=distribution_review(z,a),known=known_event_scores(z,a),paired_vs_base=paired_brier_delta_bounds(z,mass[base][typ],a),paired_vs_CV=paired_brier_delta_bounds(z,cv_mass[typ],a)) for typ,z in mass[k].items()})
    out.mkdir(parents=True,exist_ok=False);r=dict(scope='MATCHED_FROZEN_FACTUAL_ABLATION_NOT_PLANNER',bindings=bindings,cache_sha256=cache_hash,scenes=len(scenes),near_knots=sum(near_counts),knots=sum(counts),max_clock_alignment_error_s=max(clock),base=base,results=results,final_admission=False);(out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--fits',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(1);print(json.dumps(run(a.cache,a.fits,a.output,a.device),indent=2))
