#!/usr/bin/env python3
"""Audit frozen finite candidate scores. Not a verifier or training authorization."""
import argparse,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from train_curve_task_heads import TaskHeads,pack,file_sha
from audit_response_evidence import ap

def run(task,certs,output):
    report=json.loads((task/'summary.json').read_text()); labels=task/'labels.jsonl'; weights=task/'weights.pt'
    if file_sha(labels)!=report['label_sha256'] or file_sha(certs)!=report['certificate_sha256']:raise ValueError('label/certificate binding mismatch')
    rows=[json.loads(s) for s in labels.read_text().splitlines()]; tr={r['family'] for r in rows if r['split']=='training'};va=[r for r in rows if r['split']=='validation']
    if tr & {r['family'] for r in va} or not va:raise ValueError('family split')
    if any(r['general_deferral'] is not None for r in rows):raise ValueError('general deferral out of scope')
    model=TaskHeads();model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));model.eval();x,y,m,d=pack(va)
    with torch.no_grad():v,mp,dp=model(x);p=v.sigmoid().numpy();mp=mp.numpy();dp=dp.numpy()
    y=y.numpy();m=m.numpy();d=d.numpy();known=y>=0;groups=defaultdict(list)
    for i,r in enumerate(va):groups[(r['family'],r['receipt'],r['deadline'])].append(i)
    eligible=[g for g in groups.values() if any(y[i]==1 for i in g)]; ranks=[next(j+1 for j,i in enumerate(sorted(g,key=lambda i:(-p[i],i))) if y[i]==1) for g in eligible]
    def component(pred,target):
        mask=np.isfinite(target);e=pred[mask]-target[mask]
        return dict(n=int(mask.sum()),MAE=float(np.abs(e).mean()) if len(e) else None,overestimates=int((e>0).sum()),max_overestimate=float(max(0,e.max())) if len(e) else None)
    result=dict(scope='FROZEN_SCORE_DIAGNOSTIC_NOT_CERTIFICATION',label_sha256=file_sha(labels),certificate_sha256=file_sha(certs),weights_sha256=file_sha(weights),known=int(known.sum()),positive=int((y==1).sum()),unknown=int((~known).sum()),AP=ap(y[known],p[known]),TP=int(((p>=.5)&(y==1)).sum()),FP=int(((p>=.5)&(y==0)).sum()),groups=len(groups),groups_with_certified_positive=len(ranks),first_certified_ranks=ranks,top1=sum(r==1 for r in ranks),top2=sum(r<=2 for r in ranks),margin={name:component(mp[:,i],m[:,i]) for i,name in enumerate(('road','collision'))},deadline={name:component(dp[:,i],d[:,i]) for i,name in enumerate(('fixed_candidate','observation_separation'))},deadline_constant_fixed=component(np.ones(len(d)),d[:,0]),deadline_public_clock=component(np.array([r['receipt'] for r in va]),d[:,1]),formal_sc=False,training_allowed=False)
    output.mkdir(parents=True,exist_ok=False);(output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.task_dir,a.certificates,a.output)
