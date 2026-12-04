#!/usr/bin/env python3
"""Fixed held-out family, limited-label diagnostic for scoped finite task heads."""
import argparse,json,hashlib,sys,random,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.learning.supervision_objectives import viability_term,deadline_term
from rampd_core.learning.gradient_contract import audited_step
from sklearn.metrics import average_precision_score

def features(r):
    H=r['inputs']['horizon'];out=[]
    for w in sorted(r['inputs']['worlds'],key=lambda w:w['id']):
        # entire declared support, not actual realization or oracle output
        out.extend(float(o!='SILENCE') for o in w['observations'])
        for a in ('A','B','C'):
            rs=w['routes'].get(a);out.append(float(rs is not None));out.extend([z[k]/H for z in rs for k in ('open','close','offset','duration')] if rs else [0.]*8)
    return out

def run(source,out):
    p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'];rows=list(map(json.loads,p.read_text().splitlines()))
    for r in rows:
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or canonical_digest(solve_resource_game(r['inputs']['worlds'],r['inputs']['horizon']))!=canonical_digest(r['targets']):raise ValueError('teacher identity')
    tr=[r for r in rows if r['split']=='training'];va=[r for r in rows if r['split']=='validation'];torch.set_num_threads(1)
    def data(rr):
        X=torch.tensor([features(r) for r in rr]);v=torch.tensor([r['targets']['viability'] for r in rr]);d=torch.tensor([float(r['targets']['deferral_grid'] or 0)/12 for r in rr]);return X,v,d,v.bool()
    def eval_(v,d,m,p,q):
        e=(q[m]-d[m])*12;return dict(AP=float(average_precision_score(v,p)),Brier=float((p-v).square().mean()),D_MAE_ticks=float(e.abs().mean()),D_overestimate=int((e>1e-5).sum()),D_max_overestimate=float(e.clamp_min(0).max()))
    Xv,vv,dv,mv=data(va);results=[]
    for seed in (7,17,27):
        rng=random.Random(seed);order=list(tr);rng.shuffle(order)
        for n in (12,36,72):
            x,v,d,m=data(order[:n]);torch.manual_seed(seed);net=nn.Sequential(nn.Linear(x.shape[-1],32),nn.SiLU(),nn.Linear(32,2));opt=torch.optim.AdamW(net.parameters(),lr=.003);logs=[]
            for _ in range(60):
                z=net(x);terms=dict(viability=viability_term(z[:,0],v,torch.ones_like(m)),deadline=deadline_term(z[:,1].sigmoid(),d,d,m,m,torch.ones_like(m)));logs.append(audited_step(net,opt,terms,shared=list(net[0].parameters()),clip=5.))
            with torch.no_grad():z=net(Xv);metric=eval_(vv,dv,mv,z[:,0].sigmoid(),z[:,1].sigmoid());base=eval_(vv,dv,mv,torch.full_like(dv,float(v.float().mean())),torch.full_like(dv,float(d[m].mean())))
            results.append(dict(seed=seed,train_families=n,positive=int(v.sum()),metric=metric,constant=base,max_preclip=max(z['pre_clip_norm'] for z in logs),clipped=sum(z['clipped'] for z in logs)))
    report=dict(scope='FINITE_DECLARED_RESOURCE_LABEL_EFFICIENCY_NOT_PRODUCTION',results=results,validation_families=len(va),validation_positive=int(vv.sum()),updates=60,training_allowed=False,formal_sc=False,online_allowed=False);out.write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
