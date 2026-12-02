#!/usr/bin/env python3
"""Fit declared response model and intervene in a THREE-car one-lane queue.
This is an affine unit-step microcase, not WOMD, SUMO, general behavior or SC.
Learned conditional restarts use only current hypothetical features; once moving,
continuation is a declared mechanism outside the restart training domain.
"""
import argparse,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from probe_queue_conditions import examples
from rampd_core.learning.reversible_response import ConditionAgeResponse
from rampd_core.datasets.factual_dataset import file_sha
from audit_response_evidence import metrics


def simulate(predict,uniforms,lead_delay,steps=80):
    # Fixed centre positions, length=4, desired centre separation >5 for move.
    # Resource spans [-6,18] => centre contact [-8,20]. No rule gate here:
    # declared green, single lane, no cross traffic. No safety authorization.
    s=[-9,-14,-19];age=[0]*3;prev=[0]*3;started=[None]*3;entered=[None]*3;released=[None]*3;trace=[]
    for k in range(steps):
        occ=[-8<=x<=20 for x in s];eligible=[s[i]<45 and (i==0 or s[i-1]-s[i]>5) for i in range(3)]
        age=[age[i]+1 if eligible[i] else 0 for i in range(3)]
        fs=[]
        for i in range(3):
            gap=s[i-1]-s[i] if i else 60
            fs.append([s[i]/45,float(occ[i]),float(not occ[i] and -8<=s[i]+1<=20),prev[i-1] if i else 0,float(i>0),min(gap,60)/60,1.,min(age[i],10)/10])
        probs=predict(fs[1:]);moves=[int(eligible[0] and k>=lead_delay)]
        for i,p in enumerate(probs,1):
            # Common random draws by ABSOLUTE tick, not future hidden delays.
            # Model only applies to restarts within the trained progress range.
            m=eligible[i] and (prev[i] or (uniforms[k,i-1]<p if -20<=s[i]<20 else True));moves.append(int(m))
        nxt=[x+v for x,v in zip(s,moves)]
        if any(nxt[i-1]-nxt[i]<5 for i in (1,2)):raise AssertionError('declared queue separation')
        for i in range(3):
            if moves[i] and started[i] is None:started[i]=k
            if occ[i] and entered[i] is None:entered[i]=k
            if s[i]>20 and entered[i] is not None and released[i] is None:released[i]=k
        trace.append(dict(tick=k,positions=s,moves=moves,eligible=eligible,hazards=[None,*map(float,probs)],occupancy=occ));s=nxt;prev=moves
    return dict(start=started,entry=entered,release=released,trace=trace)


def run(source,out,epochs=8,pairs=128):
    if epochs<1 or pairs<1:raise ValueError('budget')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);sets=defaultdict(list)
    for line in source.open():
        r=json.loads(line);sets['training' if r['family']<6 else 'validation'].extend(examples(r))
    def pack(q):return torch.tensor([r[0] for r in q]),torch.tensor([r[1] for r in q],dtype=torch.float32),torch.tensor([r[2] for r in q],dtype=torch.bool)
    x,y,e=pack(sets['training']);v,t,ev=pack(sets['validation']);b=(10*x[:,-1]).round().long();vb=(10*v[:,-1]).round().long();probs=torch.tensor([(float(y[e&(b==i)].sum())+1)/(int((e&(b==i)).sum())+2) for i in range(11)])
    results=[]
    for seed in (7,17,27):
        torch.manual_seed(seed);model=ConditionAgeResponse(probs,8);opt=torch.optim.AdamW(model.parameters(),lr=.005)
        for _ in range(epochs):
            for ix in torch.randperm(len(x)).split(512):
                ix=ix[e[ix]]
                if not len(ix):continue
                logit=model(x[ix],b[ix]);loss=nn.functional.binary_cross_entropy_with_logits(logit,y[ix])+.02*(logit-model.logodds[b[ix]]).square().mean();opt.zero_grad();loss.backward();opt.step()
        torch.save(model.state_dict(),out/f'residual_{seed}.pt')
        with torch.no_grad():
            pred=torch.where(ev,model(v,vb).sigmoid(),0.);base=torch.where(ev,probs[vb],0.);stat=dict(residual=metrics(t.numpy(),pred.numpy()),empirical=metrics(t.numpy(),base.numpy()))
        for kind in ('empirical','residual'):
            def predict(z):
                with torch.no_grad():
                    a=torch.tensor(z,dtype=torch.float32);bins=(10*a[:,-1]).round().long();return (probs[bins] if kind=='empirical' else model(a,bins).sigmoid()).tolist()
            rng=np.random.default_rng(seed+1000);samples=[]
            for pair in range(pairs):
                u=rng.random((80,2));a=simulate(predict,u,0);b1=simulate(predict,u,4)
                if pair==0:(out/f'trace_{seed}_{kind}.json').write_text(json.dumps(dict(fast=a,slow=b1),indent=2))
                samples.append({name:[None if x is None or y is None else y-x for x,y in zip(a[name],b1[name])] for name in ('start','entry','release')})
            report={}
            for name in ('start','entry','release'):
                report[name]=[]
                for i in range(3):
                    z=[p[name][i] for p in samples if p[name][i] is not None];report[name].append(dict(known=len(z),mean_delta=float(np.mean(z)) if z else None,positive=sum(x>0 for x in z),zero=sum(x==0 for x in z),negative=sum(x<0 for x in z)))
            results.append(dict(seed=seed,kind=kind,pairs=pairs,delta_ticks=report,heldout=stat))
    summary=dict(scope='DECLARED_AFFINE_THREE_CAR_QUEUE_NOT_REAL_DRIVER_OR_SC',source_sha256=file_sha(source),train_rows=len(x),validation_rows=len(v),intervention='lead first move delay 0 vs 4 ticks; fixed history and common absolute-tick random numbers',tick_seconds=.5,results=results,formal_sc=False,real_world_training_allowed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--pairs',type=int,default=128);a=p.parse_args();run(a.source,a.output,a.epochs,a.pairs)
