#!/usr/bin/env python3
"""Finite latest-commit distribution vs independent V/D outputs. Not general D."""
import argparse,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from rampd_core.learning.gradient_contract import audited_step
from rampd_core.learning.supervision_objectives import Term
from export_exact_resource_pretraining import load_scoped
from probe_resource_sample_efficiency import features


def run(source,out,steps):
    rows=load_scoped(source);torch.set_num_threads(1);H=12
    def data(sp):
        r=[z for z in rows if z['split']==sp];x=torch.tensor([features(z) for z in r]);d=torch.tensor([z['targets']['deferral_grid'] if z['targets']['viability'] else -1 for z in r]);v=(d>=0).float();grid=(d[:,None]>=torch.arange(H+1)[None,:]).float();return x,d,v,grid
    X,d,v,g=data('training');Xv,dv,vv,gv=data('validation');m=d>=0;mv=dv>=0
    def metric(p,q,s):
        err=q[mv]-dv[mv];return dict(AP=float(average_precision_score(vv,p)),Brier=float((p-vv).square().mean()),D_MAE_ticks=float(err.abs().mean()),D_overestimate=int((err>1e-5).sum()),D_max_overestimate=float(err.clamp_min(0).max()),grid_Brier=float((s-gv).square().mean()),monotonic_violations=int((s[:,1:]>s[:,:-1]+1e-7).sum()))
    base=metric(torch.full_like(vv,float(v.mean())),torch.full_like(vv,float(d[m].float().median())),g.mean(0).expand_as(gv));results=[]
    for seed in (7,17,27):
        for mode in ('independent','distribution','distribution_cdf'):
            torch.manual_seed(seed);net=nn.Sequential(nn.Linear(X.shape[-1],32),nn.SiLU(),nn.Linear(32,2 if mode=='independent' else H+2));opt=torch.optim.AdamW(net.parameters(),lr=.003);logs=[]
            def predict(z):
                if mode=='independent':
                    p=z[:,0].sigmoid();q=z[:,1].sigmoid()*H
                    # Point-estimate induced threshold distribution for comparison,
                    # not a calibrated categorical distribution.
                    s=p[:,None]*(torch.arange(H+1)[None,:]<=q[:,None]).float();return p,q,s
                prob=z.softmax(-1);s=prob[:,1:].flip(-1).cumsum(-1).flip(-1);conditional=prob[:,1:]/prob[:,1:].sum(-1,keepdim=True).clamp_min(1e-12);q=(conditional.cumsum(-1)<.5).sum(-1).float();return s[:,0],q,s
            for _ in range(steps):
                z=net(X)
                if mode=='independent':terms=dict(v=Term(F.binary_cross_entropy_with_logits(z[:,0],v),len(v),'finite viability'),d=Term((z[m,1].sigmoid()-d[m]/H).square().mean(),int(m.sum()),'normalized finite D'))
                else:
                    terms=dict(distribution=Term(F.cross_entropy(z,d+1),len(d),'finite latest-commit categorical including infeasible'))
                    if mode=='distribution_cdf':
                        _,_,s=predict(z);terms['cdf']=Term((s-g).square().mean(),g.numel(),'nested grid feasibility Brier')
                logs.append(audited_step(net,opt,terms,shared=list(net[0].parameters()),clip=5.))
            with torch.no_grad():p,q,s=predict(net(Xv));r=metric(p,q,s)
            results.append(dict(seed=seed,mode=mode,metric=r,max_preclip=max(t['pre_clip_norm'] for t in logs),clipped=sum(t['clipped'] for t in logs)))
    out.parent.mkdir(parents=True,exist_ok=True);summary=dict(scope='DECLARED_EXACT_GRID_PRETRAINING_DIAGNOSTIC_NOT_CONTINUOUS_DEADLINE',families=len(rows),validation_families=len(Xv),validation_viable=int(vv.sum()),baseline=base,results=results,steps=steps,training_allowed=False,online_allowed=False,formal_sc=False);out.write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=100);a=p.parse_args();run(a.source,a.output,a.steps)
