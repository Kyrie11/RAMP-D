#!/usr/bin/env python3
"""Targeted stress families (not frequency-calibrated traffic). Completion
supervision shares the exact same teacher; no new expensive label computation.
"""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.learning.resource_label_contract import independent_grid
from rampd_core.datasets.split_manifest import canonical_digest
from export_exact_resource_pretraining import load_scoped
from probe_resource_sample_efficiency import features


def stress(seed,kind,d):
 r=random.Random(seed);H=12;W=[]
 for branch in ('A','B'):
  for v in range(2):
   routes={};a='C' if kind=='common' else branch
   # Guarantee the prescribed decision boundary by one limiting world,
   # vary route durations, windows and receipt times elsewhere.
   length=r.randint(2,min(5,H-d));n1=r.randint(1,length-1);n2=length-n1;open_=r.randint(0,d);close=d+length if branch=='A' and v==0 else r.randint(d+length,H+1)
   receipt=None if kind=='common' else r.randint(0,d)
   if kind=='blocked':receipt=d+1;close=d+length
   routes[a]=[dict(resource=a+':entry',open=open_,close=r.randint(d+n1,max(d+n1,close)),offset=0,duration=n1),dict(resource=a+':exit',open=r.randint(0,d+n1),close=close,offset=n1,duration=n2)]
   W.append(dict(id=branch+str(v),routes=routes,observations=[branch if receipt is not None and t>=receipt else 'SILENCE' for t in range(H+1)]))
 return W,H


def data(seed,n,split):
 rows=[];seen=set()
 for k in range(n):
  kind=('common','branch','blocked')[k%3];d=(k//3)%11;W,H=stress(seed+k,kind,d);inp=dict(worlds=W,horizon=H);t=solve_resource_game(W,H);v=independent_grid(W,H)
  if v!=[g['worst_completion'] for g in t['grid']]:raise ValueError('independent oracle')
  if t['deferral_grid']!=(None if kind=='blocked' else d):raise ValueError('boundary construction')
  fp=canonical_digest(inp)
  if fp in seen:raise ValueError('duplicate stress family')
  seen.add(fp);row=dict(family=f'stress:{seed+k}',split=split,kind=kind,inputs=inp,targets=t,formal_sc=False,training_allowed=False,online_allowed=False);row['digest']=canonical_digest(row);rows.append(row)
 return rows


def matrix(rows):
 X=torch.tensor([features(r) for r in rows]);D=torch.tensor([r['targets']['deferral_grid'] if r['targets']['viability'] else -1 for r in rows]);C=torch.tensor([r['targets']['earliest_robust_completion'] if r['targets']['viability'] else -1 for r in rows]);return X,D,C

def metrics(p,q,D,C,pc=None):
 viable=D>=0;time=(q[viable].cumsum(-1)<.5).sum(-1).float();err=time-D[viable];s=p[:,1:].flip(-1).cumsum(-1).flip(-1);y=(D[:,None]>=torch.arange(13)).float();out=dict(AP=float(average_precision_score(viable,p[:,1:].sum(-1))),Brier=float((p[:,1:].sum(-1)-viable.float()).square().mean()),grid_Brier=float((s-y).square().mean()),D_MAE=float(err.abs().mean()),D_overestimate=int((err>0).sum()),positive=int(viable.sum()),tail_0_1_7plus_MAE=float(err[((D[viable]<=1)|(D[viable]>=7))].abs().mean()) if ((D[viable]<=1)|(D[viable]>=7)).any() else None)
 if pc is not None:out['completion_MAE']=float(((pc[viable].cumsum(-1)<.5).sum(-1)-C[viable]).abs().float().mean())
 return out


def run(source,out,epochs):
 torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);old=load_scoped(source);tr=[r for r in old if r['split']=='training'];va=[r for r in old if r['split']=='validation'];st=data(198100,132,'training');sv=data(198400,66,'validation');allrows=st+sv;ids=[canonical_digest(r['inputs']) for r in old+allrows];assert len(ids)==len(set(ids));(out/'stress_rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in allrows));report=[]
 X,D,C=matrix(tr);Xs,Ds,Cs=matrix(st);Xv,Dv,Cv=matrix(va);Xt,Dt,Ct=matrix(sv);mean=X.mean(0);scale=X.std(0,unbiased=False).clamp_min(.05)
 # Compare fixed update count, same initialization. Stress examples are a
 # deliberately different training distribution, not an unbiased prior.
 for seed in (7,17,27):
  for mode in ('original','stress_augmented','stress_completion_shared','stress_completion_detached'):
   torch.manual_seed(seed);net=nn.Sequential(nn.Linear(X.shape[1],32),nn.SiLU());head=nn.Linear(32,14);completion=nn.Linear(32,13);opt=torch.optim.AdamW(list(net.parameters())+list(head.parameters())+list(completion.parameters()),lr=.003);g=torch.Generator().manual_seed(seed);clipped=0;maxnorm=0.
   for _ in range(epochs):
    for ix in torch.randperm(len(D),generator=g).split(128):
     x,d,c=X[ix],D[ix],C[ix]
     if mode!='original':
      # replace 16 rows by independent stress train samples, same batch/update budget
      si=torch.randint(len(Ds),(min(16,len(ix)),),generator=g);n=len(si);x=torch.cat([x[:-n],Xs[si]]);d=torch.cat([d[:-n],Ds[si]]);c=torch.cat([c[:-n],Cs[si]])
     z=net((x-mean)/scale);logits=head(z);prob=logits.softmax(-1);tail=prob[:,1:].flip(-1).cumsum(-1).flip(-1);loss=nn.functional.cross_entropy(logits,d+1)+(tail-(d[:,None]>=torch.arange(13)).float()).square().mean();m=d>=0
     if mode.endswith(('shared','detached')) and m.any():
      h=z[m] if mode.endswith('shared') else z[m].detach();loss=loss+.5*nn.functional.cross_entropy(completion(h),c[m]);
     opt.zero_grad(set_to_none=True);loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(head.parameters())+list(completion.parameters()),5.,error_if_nonfinite=True));clipped+=norm>5;maxnorm=max(norm,maxnorm);opt.step()
   def evaluate(x,d,c):
    with torch.no_grad():z=net((x-mean)/scale);p=head(z).softmax(-1);q=p[:,1:]/p[:,1:].sum(-1,keepdim=True).clamp_min(1e-12);return metrics(p,q,d,c,completion(z).softmax(-1) if mode.endswith(('shared','detached')) else None)
   rr=dict(seed=seed,mode=mode,original_validation=evaluate(Xv,Dv,Cv),stress_validation=evaluate(Xt,Dt,Ct),clipped=clipped,maxnorm=maxnorm);report.append(rr);print(rr,flush=True)
 s=dict(scope='TARGETED_FINITE_GRID_STRESS_NOT_POPULATION_CALIBRATION',original_source_sha256=hashlib.sha256((source/'rows.jsonl').read_bytes()).hexdigest(),stress_training=len(st),stress_validation=len(sv),grid_queries=len(allrows)*13,histogram={split:dict(Counter(str(r['targets']['deferral_grid']) for r in allrows if r['split']==split)) for split in ('training','validation')},results=report,formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=15);a=p.parse_args();run(a.source,a.output,a.epochs)
