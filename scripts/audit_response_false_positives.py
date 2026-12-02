#!/usr/bin/env python3
"""Declared compliant response comparison, exact source replay. Not real traffic."""
import argparse,json,sys
from pathlib import Path
from collections import defaultdict,Counter
from audit_response_path import threshold_report
from audit_response_evidence import metrics
from probe_queue_conditions import IDS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from probe_queue_conditions import examples
from rampd_core.learning.reversible_response import ConditionAgeResponse
from rampd_core.datasets.factual_dataset import file_sha

def run(source,out,epochs=8):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);sets=defaultdict(list);contexts=[]
    for line in source.open():
        r=json.loads(line);sp='training' if r['family']<6 else 'validation';q=list(examples(r));sets[sp].extend(q)
        if sp=='validation':
            for z,y,eligible,reason,actor,k in q:
                contexts.append(dict(age=round(z[-1]*10),delay=r['reaction'][IDS.index(actor)],reason=reason,actor=actor,entry=bool(z[2]),lead=bool(z[4]),perceived=bool(z[6]),gap=round(z[5]*60),family=r['family']))
    def pack(q):return torch.tensor([r[0] for r in q]),torch.tensor([r[1] for r in q],dtype=torch.float32),torch.tensor([r[2] for r in q],dtype=torch.bool)
    x,y,e=pack(sets['training']);v,t,ev=pack(sets['validation']);b=(10*x[:,-1]).round().long();vb=(10*v[:,-1]).round().long()
    probs=torch.tensor([(float(y[e&(b==i)].sum())+1)/(int((e&(b==i)).sum())+2) for i in range(11)])
    empirical_p=torch.where(ev,probs[vb],0.)
    def measure(p):
        fp=(p>=.5)&(t==0);new=fp&(empirical_p<.5);removed=(empirical_p>=.5)&(t==0)&~fp
        groups=lambda mask:{key:dict(Counter(str(contexts[i][key]) for i in torch.nonzero(mask).flatten().tolist())) for key in contexts[0]}
        p=p.clamp(1e-7,1-1e-7);return dict(BCE=float(nn.functional.binary_cross_entropy(p,t)),eligible_BCE=float(nn.functional.binary_cross_entropy(p[ev],t[ev])),Brier=float((p-t).square().mean()),TP=int(((p>=.5)&(t==1)).sum()),FP=int(((p>=.5)&(t==0)).sum()),AP=metrics(t.numpy(),p.numpy())['AP'],threshold_sweep=threshold_report(t.numpy(),p.numpy()),FP_group=groups(fp),added_FP_group=groups(new),removed_FP_group=groups(removed),added_FP=int(new.sum()),removed_FP=int(removed.sum()),blocked_FP=int((fp&~ev).sum()))
    base=measure(torch.where(ev,probs[vb],0.));res=[]
    for seed in (7,17,27):
        for kind in ('mlp','empirical_residual'):
            torch.manual_seed(seed);m=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1)) if kind=='mlp' else ConditionAgeResponse(probs,8);opt=torch.optim.AdamW(m.parameters(),lr=.005)
            def forward(z,age):return m(z).squeeze(-1) if kind=='mlp' else m(z,age)
            for ep in range(epochs):
                for ix in torch.randperm(len(x)).split(512):
                    ix=ix[e[ix]]
                    if not len(ix):continue
                    p=forward(x[ix],b[ix]);loss=nn.functional.binary_cross_entropy_with_logits(p,y[ix]);
                    if kind=='empirical_residual':loss=loss+.02*(p-m.logodds[b[ix]]).square().mean()
                    opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():p=torch.where(ev,forward(v,vb).sigmoid(),0.);row=dict(seed=seed,kind=kind,**measure(p));res.append(row);print(seed,kind,row['BCE'],row['AP'],row['FP'],flush=True)
    result=dict(scope='DECLARED_ONLY_DIAGNOSTIC_DELAY_TRUTH_USED_FOR_ERROR_GROUPS_NOT_INPUT',source_sha256=file_sha(source),train_rows=len(x),validation_rows=len(v),empirical=base,age_probabilities=probs.tolist(),results=res,formal_sc=False,real_world_training_allowed=False,release_default_weights_changed=False);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);a=p.parse_args();run(a.source,a.output,a.epochs)
