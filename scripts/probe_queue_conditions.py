#!/usr/bin/env python3
"""Declared per-world restart hazard and matched lead-delay interventions.
Private current states are hypothetical-world inputs, never public ego truth.
Source replay, held-out family split; not real-driver or continuous-time evidence.
"""
import argparse,json,sys,math
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import rollout,supervision,IDS,ROSTER
from rampd_core.datasets.factual_dataset import file_sha
import torch
from torch import nn

def examples(run):
    # Verify source before exposing conditional labels.
    list(supervision(run,'training' if run['family']<6 else 'validation'))
    for k,f in enumerate(run['frames']):
        for j,i in enumerate(IDS):
            if i=='e' or f['features'][j][1]!=0 or not -20<=f['state'][i]<20:continue
            a,prev,gap,lead_move,has_lead,s,occ,entry,perceived,actual=f['features'][j]
            # No actual permit, delay truth or future action in features.
            z=[s,occ,entry,lead_move,has_lead,gap,perceived,a]
            yield (z,int(f['actions'][i]),bool(f['eligible'][j]),f['reasons'][j],i,k)

def main(source,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);sets=defaultdict(list);runs=0
    for line in source.open():
        r=json.loads(line);sets['training' if r['family']<6 else 'validation'].extend(examples(r));runs+=1
    def pack(q):return torch.tensor([r[0] for r in q]),torch.tensor([r[1] for r in q],dtype=torch.float32),torch.tensor([r[2] for r in q],dtype=torch.bool)
    x,y,e=pack(sets['training']);v,t,ev=pack(sets['validation']);res=[]
    def measure(p):
        p=p.clamp(1e-7,1-1e-7);return dict(BCE=float(nn.functional.binary_cross_entropy(p,t)),Brier=float((p-t).square().mean()),TP=int(((p>=.5)&(t==1)).sum()),TN=int(((p<.5)&(t==0)).sum()),eligible_BCE=float(nn.functional.binary_cross_entropy(p[ev],t[ev])),blocked_false_positive=int(((p>=.5)&~ev).sum()))
    # Empirical conditional hazard with known compliant eligibility: age is
    # a derived current-world quantity; it does not encode a true delay.
    bins=(10*x[:,-1]).round().long();vb=(10*v[:,-1]).round().long();prob=torch.tensor([(float(y[e&(bins==b)].sum())+1)/(int((e&(bins==b)).sum())+2) for b in range(11)]);base=measure(torch.where(ev,prob[vb],0.))
    for seed in (7,17,27):
        for name,columns,gate in [('history_position',[0,1,2,3,4],False),('gap_perception',[0,1,2,3,4,5,6],False),('condition_age',list(range(8)),True)]:
            torch.manual_seed(seed);m=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1));opt=torch.optim.AdamW(m.parameters(),lr=.005);mask=torch.zeros(8);mask[columns]=1
            for ep in range(8):
                for ix in torch.randperm(len(x)).split(512):
                    if gate:ix=ix[e[ix]]
                    if not len(ix):continue
                    loss=nn.functional.binary_cross_entropy_with_logits(m(x[ix]*mask).squeeze(-1),y[ix]);opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():p=m(v*mask).squeeze(-1).sigmoid();p=torch.where(ev,p,0.) if gate else p
            res.append(dict(seed=seed,kind=name,**measure(p)));torch.save(m.state_dict(),out/f'{name}_{seed}.pt')
    # Change only B-direction leader reaction, keeping follower delay and
    # every external configuration fixed. Entry = first sampled contact.
    pairs=[]
    for family,wait,ack,initial,release in product(range(9),(0,8),(1,3),(0,5),((0,0,0,0),(0,2,0,1))):
        cfg=dict(family=family,wait=wait,ack=ack,initial_ack=initial,release=release,green=16 if family<6 else 19,steps=120)
        a=rollout(**cfg,reaction=(0,1,0,1));b=rollout(**cfg,reaction=(0,1,3,1))
        def entry(r,i):return next((f['tick'] for f in r['frames'] if f['occupancy'][i]),None)
        ea,eb=[entry(a,i) for i in ('b','c')],[entry(b,i) for i in ('b','c')]
        pairs.append(dict(family=family,configuration=cfg,fast_reaction=[0,1,0,1],slow_reaction=[0,1,3,1],fast_digest=a['digest'],slow_digest=b['digest'],fast=ea,slow=eb,delta=[None if u is None or v is None else v-u for u,v in zip(ea,eb)]))
    (out/'interventions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in pairs));stats={k:dict(rows=len(q),positive=sum(r[1] for r in q),negative=sum(not r[1] for r in q),eligible=sum(r[2] for r in q),reasons=dict(Counter(r[3] for r in q))) for k,q in sets.items()};report=dict(scope='DECLARED_CONDITIONAL_WORLD_RESTART_NOT_PUBLIC_REAL_DRIVER',source_sha256=file_sha(source),source_runs=runs,counts=stats,age_baseline=base,results=res,intervention_pairs=len(pairs),leader_entry_delayed=sum(p['delta'][0] is not None and p['delta'][0]>0 for p in pairs),follower_entry_delayed=sum(p['delta'][1] is not None and p['delta'][1]>0 for p in pairs),all_entry_known=sum(None not in p['delta'] for p in pairs),formal_sc=False,real_world_training_allowed=False,full_joint_training_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.source,a.output)
