#!/usr/bin/env python3
"""Small train/dev diagnostic on exact public information cells. The model
sees the allowed hypotheses, current cell membership and public time only.
This is not a physical margin or general deadline model and not a checkpoint
release. The exact structural solver remains the stronger reference.
"""
import argparse,json,sys,math
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
import torch
from torch import nn
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from build_scoped_final_catalog import register
from rampd_core.learning.supervision_objectives import viability_term,deadline_term
from rampd_core.datasets.split_manifest import canonical_digest

def run(source,out,epochs=25,seed=7):
    if epochs<1:raise ValueError('epochs')
    entry=register(source,'finite');torch.set_num_threads(1);torch.manual_seed(seed)
    fam={x['family']:x for x in map(json.loads,(source/'families.jsonl').open())};sets={s:[] for s in ('training','validation')}
    for r in map(json.loads,(source/'cells.jsonl').open()):
        f=fam[r['family']];z=f['source'];d=float(Q(z['task']['deadline']));t=float(Q(r['anchor_s']));sup=set(r['support']);x=[]
        if f['split']!=r['split'] or f['source_digest']!=r['source_digest'] or canonical_digest(z)!=r['source_digest'] or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('cell/source binding')
        for w in z['worlds']:
            a=[float(w['id'] in sup)];rr={v['name']:v for v in w['routes']}
            for n in z['task']['allowed_routes']:
                q=rr.get(n);a+=([1]+[float(Q(q[k]))/d for k in ('open','close','traversal','tail')]) if q else [0]*5
            a += [float(w['receipt'] is not None),float(Q(w['receipt'] or '0'))/d,float(w['message']=='A'),float(w['message']=='B')];x.extend(a)
        targs=r['targets'];v=targs['viability'];remaining=targs['remaining_forced_wait_s'];known=remaining is not None
        if known!=bool(v) or (known and not 0<=float(Q(remaining))<=d-t):raise ValueError('finite deadline mask')
        sets[r['split']].append((x+[t/d],v,float(Q(remaining))/d if known else 0.,known))
    pack=lambda r:(torch.tensor([x[0] for x in r],dtype=torch.float32),torch.tensor([x[1] for x in r]),torch.tensor([x[2] for x in r],dtype=torch.float32),torch.tensor([x[3] for x in r]))
    X,Y,D,K=pack(sets['training']);x,y,d,k=pack(sets['validation']);model=nn.Sequential(nn.Linear(X.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2));opt=torch.optim.AdamW(model.parameters(),lr=.003);history=[]
    def loss(p,y,d,k):
        auth=torch.ones_like(k);a=viability_term(p[:,0],y,auth);b=deadline_term(p[:,1],d,d,k,k,auth)
        return a.value+(b.value if b.value is not None else 0),a.denominator,b.denominator
    for _ in range(epochs):
        total=0.
        for ix in torch.randperm(len(X)).split(128):
            opt.zero_grad();l,_,_=loss(model(X[ix]),Y[ix],D[ix],K[ix]);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(l.detach())*len(ix)
        history.append(total/len(X))
    from sklearn.metrics import average_precision_score
    with torch.no_grad():
        p=model(x);prob=p[:,0].sigmoid();prior=Y.float().mean();constant=D[K].mean();r=dict(learned_AP=float(average_precision_score(y,prob)),prior_AP=float(y.float().mean()),learned_Brier=float((prob-y).square().mean()),prior_Brier=float((prior-y).square().mean()),learned_deadline_MAE_s=float((p[k,1]-d[k]).abs().mean()*12),constant_deadline_MAE_s=float((constant-d[k]).abs().mean()*12),learned_deadline_overestimate=int((p[k,1]>d[k]).sum()),exact_structure_Brier=0.,exact_structure_deadline_MAE_s=0.)
    out.mkdir(parents=True,exist_ok=False);res=dict(scope='FINITE_SAFE_WAIT_CELL_LEARNING_DIAGNOSTIC_NOT_TRAINING_RELEASE',source=entry,train_cells=len(X),dev_cells=len(x),train_families=sum(v['split']=='training' for v in fam.values()),dev_families=sum(v['split']=='validation' for v in fam.values()),train_deadline_known=int(K.sum()),dev_deadline_known=int(k.sum()),epochs=epochs,seed=seed,training_loss_first=history[0],training_loss_last=history[-1],results=r,online_allowed=False,training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=25);p.add_argument('--seed',type=int,default=7);a=p.parse_args();print(run(a.source,a.output,a.epochs,a.seed))
