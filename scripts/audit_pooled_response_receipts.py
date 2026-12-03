#!/usr/bin/env python3
"""Pool equal-draw independent sample seeds on IDENTICAL scene/actor labels.
This is an offline diagnostic, not new independent scenes or calibrated safety.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds

def run(paths,draws,output):
    maps=[];metadata=[];seeds=set();binding=None
    for p in paths:
        s=json.loads((p/'summary.json').read_text());seed=s['sample_seed'];b=(s['scope'],s['base_binding'],s['hashes'],s['split_gate'])
        if seed in seeds or binding is not None and b!=binding:raise ValueError('seed/binding mismatch')
        seeds.add(seed);binding=b;f=p/'actor_rows.jsonl';rows={}
        for line in f.read_text().splitlines():
            r=json.loads(line)
            if r['draws']!=draws:continue
            key=(r['scene'],r['actor_index'])
            if key in rows:raise ValueError('duplicate actor row')
            rows[key]=r
        if not rows:raise ValueError('no draw rows')
        maps.append(rows);metadata.append(dict(seed=seed,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    keys=sorted(maps[0]);ref=maps[0]
    for m in maps:
        if set(m)!=set(keys) or any(m[k]['allowed']!=ref[k]['allowed'] or not np.allclose(m[k]['exact_pre'],ref[k]['exact_pre'],atol=1e-7,rtol=0) for k in keys):raise ValueError('label/actor/exact distribution mismatch')
    y=np.array([ref[k]['allowed'] for k in keys],dtype=bool);exact=np.array([ref[k]['exact_pre'] for k in keys]);p,q=(np.mean([np.array([m[k][name] for k in keys]) for m in maps],axis=0) for name in ('sample_pre','sample_post'))
    known=y[:,0]!=y[:,1:].any(1);target=~y[:,0];out={}
    for name,z in [('exact_pre',exact),('pooled_pre',p),('pooled_post',q)]:
        pred=z[:,1:].sum(1);out[name]=dict(AP=float(average_precision_score(target[known],pred[known])),Brier=float(np.mean((pred[known]-target[known])**2)),distribution=distribution_review(z,y))
    delta=paired_brier_delta_bounds(q,p,y);scene=np.array([k[0] for k in keys]);groups=[np.where(scene==s)[0] for s in sorted(set(scene))];rng=np.random.default_rng(127);bootstrap=[]
    for step in sorted({1,5,10,20,y.shape[1]-1}):
        x=q[:,1:step+1].sum(1);z=p[:,1:step+1].sum(1);yes=y[:,1:step+1].any(1);no=y[:,0]|y[:,step+1:].any(1);d0=x*x-z*z;d1=(1-x)**2-(1-z)**2;upper=np.maximum(np.where(yes,d1,-np.inf),np.where(no,d0,-np.inf));lower=np.minimum(np.where(yes,d1,np.inf),np.where(no,d0,np.inf));samples=[]
        for _ in range(1000):
            ix=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);samples.append([lower[ix].mean(),upper[ix].mean()])
        a=np.array(samples);bootstrap.append(dict(step=step,changed_rows=int((np.abs(x-z)>1e-12).sum()),scenes_changed=sum(bool((np.abs(x[ix]-z[ix])>1e-12).any()) for ix in groups),lower_percentile_025=float(np.quantile(a[:,0],.025)),upper_percentile_975=float(np.quantile(a[:,1],.975))))
    report=dict(scope='POOLED_REUSED_DEV_MONTE_CARLO_DIAGNOSTIC_NOT_NEW_SCENES',scenes=len(groups),actors=len(keys),known=int(known.sum()),positive=int(target[known].sum()),draws_per_seed=draws,total_draws_per_scene=draws*len(maps),sources=metadata,metrics=out,paired=delta,scene_cluster_bootstrap=bootstrap,formal_sc=False)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,nargs='+',required=True);p.add_argument('--draws',type=int,default=128);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source,a.draws,a.output);print([(k,v['AP'],v['Brier'],v['distribution']['zero_allowed_mass']) for k,v in r['metrics'].items()]);print(r['paired']);print(r['scene_cluster_bootstrap'])
