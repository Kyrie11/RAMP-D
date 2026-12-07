#!/usr/bin/env python3
"""Diagnostic partial-label learning from existing indexed start proxies.
No official model checkpoint or training permission is emitted. No future input.
"""
import argparse,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
import torch
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def features(d,scope):
    if scope=='mapfree':return [1.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]
    if scope!='geometry_context':raise ValueError('scope')
    ls=d['leader_candidates'];l=min(ls,key=lambda v:v['gap_m']) if ls else None;signals=[v['current_recorded_state'] for v in d['recorded_signal_hypotheses']]
    return [0.,float(len(ls)),float(l is not None),float(l['gap_m']) if l else 0.,float(l['relative_speed_mps']) if l else 0.,float(len(d['lane_hypotheses'])),float(len(signals)),float(any('STOP' in str(s) for s in signals)),float(any('GO' in str(s) for s in signals)),float(any('CAUTION' in str(s) for s in signals)),float(d['leader_candidates_truncated'])]

def load(index,geometry,recovery):
    s=json.loads((index/'summary.json').read_text());p=index/'references.jsonl';sources={1:geometry/'raw_queue_context.jsonl',3:recovery/'mapfree_motion.jsonl'}
    if sha(p)!=s['index_sha256'] or any(sha(f)!=s['sources'][i]['sha256'] for i,f in sources.items()):raise ValueError('index/source hash')
    seen=set();splits={};x=[];a=[];meta=[];files={i:f.open('rb') for i,f in sources.items()}
    try:
        for l in p.open():
            r=json.loads(l)
            if r['kind']!='start_proxy':continue
            i=r['source'];f=files[i];f.seek(r['offset']);raw=f.read(r['length']);d=json.loads(raw)
            if hashlib.sha256(raw).hexdigest()!=r['sha256'] or (d['scenario_id'],d['split'])!=(r['scenario_id'],r['split']) or r['feature_scope']!=s['sources'][i]['scope'] or r['training_allowed'] or r['online_allowed']:raise ValueError('reference')
            if d['split'] not in ('training','validation') or splits.setdefault(d['scenario_id'],d['split'])!=d['split']:raise ValueError('split leakage')
            key=(d['source_digest'],d['actor_id'],d['cutoff']);allowed=(d['first_sampled_start'] if i==3 else d['targets']['first_sampled_start'])['allowed']
            if key in seen or len(allowed)!=31 or any(type(v) is not bool for v in allowed) or not any(allowed):raise ValueError('target roster')
            seen.add(key);a.append(allowed);x.append(features(d,r['feature_scope']));meta.append((d['split'],r['feature_scope']))
    finally:
        for f in files.values():f.close()
    x=np.asarray(x,dtype=np.float32);a=np.asarray(a,dtype=bool)
    if not np.isfinite(x).all():raise ValueError('feature finite')
    return x,a,np.asarray(meta)


def fit(x,a,v,*,conditional,steps=70):
    # A categorical first-event distribution is equivalent to a discrete
    # hazard law, but uses a tiny linear logit model for this diagnostic.
    x=torch.from_numpy(x);a=torch.from_numpy(a);v=torch.from_numpy(v);info=~a.all(-1);x=x[info];a=a[info]
    n=x.shape[1] if conditional else 0
    weight=torch.nn.Parameter(torch.zeros(n,31));bias=torch.nn.Parameter(torch.zeros(31));params=[bias]+([weight] if n else [])
    def logits(z):return bias[None].expand(len(z),-1)+(z@weight if n else 0.)
    opt=torch.optim.LBFGS(params,lr=1.,max_iter=steps,line_search_fn='strong_wolfe',tolerance_grad=1e-6)
    def closure():
        opt.zero_grad();lp=logits(x).log_softmax(-1);loss=-torch.logsumexp(lp.masked_fill(~a,-torch.inf),-1).mean()+(0.001*weight.square().mean() if n else 0.);loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():return logits(v).double().softmax(-1).numpy()


def run(index,geometry,recovery):
    from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
    torch.set_num_threads(1);x,a,meta=load(index,geometry,recovery);tr=meta[:,0]=='training';va=~tr
    mu=x[tr].mean(0);sd=x[tr].std(0);x=((x-mu)/np.maximum(sd,1e-4)).clip(-8,8)
    p=fit(x[tr],a[tr],x[va],conditional=False);q=fit(x[tr],a[tr],x[va],conditional=True);mask=a[va];known=mask[:,0]!=mask[:,1:].any(1);y=~mask[known,0]
    def m(z):
        zz=z[known,1:].sum(1);return dict(known=len(y),positive=int(y.sum()),ap=float(average_precision_score(y,zz)),brier=float(brier_score_loss(y,zz)),nll=float(log_loss(y,zz,labels=[0,1])),partial=distribution_review(z,mask))
    return dict(scope='DIAGNOSTIC_PARTIAL_START_NOT_FORMAL_TRAINING_OR_ONLINE',train=int(tr.sum()),validation=int(va.sum()),constant=m(p),conditional=m(q),paired=paired_brier_delta_bounds(q,p,mask),training_allowed=False,formal_sc=False,online_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.index,a.geometry,a.recovery);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print({k:{v:x for v,x in r[k].items() if v!='partial'} for k in ('constant','conditional')})
