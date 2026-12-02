#!/usr/bin/env python3
"""Actual replay-labelled candidate task scores in a finite curved policy family.
Separate margin components and fixed-option decision clock; not general D_defer.
No score authorizes controls. Geometry families held out, no real-world claim.
"""
import argparse,sys,json,math
from pathlib import Path
from itertools import product
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.learning.supervision_objectives import viability_term,margin_bound_term,deadline_term
from rampd_core.datasets.factual_dataset import file_sha

def generate(certs):
    from rampd_core.curved_branch_reference import INITIAL,PREFIX,TAILS,WORLDS,verify_path,digest
    if set(certs)!={'prefix',*TAILS} or len(certs['prefix'])!=1:raise ValueError('certificate roster')
    end=certs['prefix'][0]['endpoint'];rows=[]
    # Vary obstacle extent independently of receipt and deadline; no future
    # realized world identity in input. All hypothetical world boxes are given.
    for f,b in enumerate((.96,1.02,1.08,1.13,1.18,1.24,1.30,1.36,1.42)):
        worlds={'upper':dict(obstacle=((9.,12.),(-2.5,-b)),opens='1/4'),'lower':dict(obstacle=((9.,12.),(b,2.5)),opens='3/8')}
        pre={w:verify_path(INITIAL,certs['prefix'],[PREFIX],w,world_override=cfg) for w,cfg in worlds.items()}
        tail={o:{w:verify_path(end,certs[o],TAILS[o],w,Q(1),True,world_override=cfg,deadline=Q(4)) for w,cfg in worlds.items()} for o in TAILS}
        for receipt,deadline in product((1,2),(3,4,5)):
            opts=list(product(TAILS,repeat=2)) if receipt==1 else [(w,w) for w in TAILS]
            for choices in opts:
                checks=[tail[o][w] for w,o in zip(worlds,choices)];ok=all(pre[w]['ok'] and c['ok'] for w,c in zip(worlds,checks)) and deadline>=4;bad=deadline<4 or any(c['endpoint_collision_proved'] for c in checks)
                if ok and bad:raise AssertionError('contradictory evidence')
                # If deadline<4, this *fixed duration candidate* is infeasible,
                # not arbitrary continuous control. Unknown verification is masked.
                target=1 if ok else 0 if bad else -1
                m=[None,None]
                if ok:
                    slabs=[z for w,c in zip(worlds,checks) for z in pre[w]['rows']+c['rows']];m=[min(z['road_lower'] for z in slabs),min(z['collision_lower'] for z in slabs)]
                # Fixed prefix/option policy starts exactly at tick 1. T is a
                # separate quantity; general dynamic deferral remains unknown.
                D=1. if ok and deadline==4 else None
                x=[b/2,receipt/4,deadline/5,float(choices[0]=='upper'),float(choices[1]=='upper'),.25/4,.375/4,1/4,3/4]
                rows.append(dict(family=f,split='training' if f%3!=2 else 'validation',inputs=x,receipt=receipt,deadline=deadline,choices=choices,viability=target,margin_components=m,fixed_candidate_decision=D,observation_separation=float(receipt),general_deferral=None,scope='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES',binding=digest(dict(worlds=worlds,receipt=receipt,deadline=deadline,choices=choices,certificate_digest=digest(certs))),formal_sc=False))
    return rows

class TaskHeads(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU());self.viability=nn.Linear(32,1);self.margin=nn.Linear(32,2);self.deadline=nn.Linear(32,2)
    def forward(self,x):
        z=self.encoder(x);return self.viability(z).squeeze(-1),self.margin(z),self.deadline(z)

def pack(rows):
    t=lambda x:torch.tensor(x,dtype=torch.float32);m=t([[v if v is not None else float('nan') for v in r['margin_components']] for r in rows]);d=t([[r['fixed_candidate_decision'] if r['fixed_candidate_decision'] is not None else float('nan'),r['observation_separation']] for r in rows]);return t([r['inputs'] for r in rows]),torch.tensor([r['viability'] for r in rows]),m,d

def terms(model,b):
    x,y,m,d=b;v,mp,dp=model(x);km=torch.isfinite(m);kd=torch.isfinite(d);return {'viability':viability_term(v,y,torch.ones_like(y,dtype=torch.bool)),'margin':margin_bound_term(mp,m,km,torch.ones_like(km)),'deadline':deadline_term(dp,d,d,kd,kd,torch.ones_like(kd))}

def run(certpath,out,epochs=120):
    torch.set_num_threads(2);torch.manual_seed(7);out.mkdir(parents=True,exist_ok=False);certs=json.loads(certpath.read_text());rows=generate(certs);tr=pack([r for r in rows if r['split']=='training']);va=pack([r for r in rows if r['split']=='validation']);model=TaskHeads();opt=torch.optim.AdamW(model.parameters(),lr=.005)
    def evaluate(b):
        with torch.no_grad():
            ts=terms(model,b);v,m,d=model(b[0]);k=b[1]>=0;return dict(loss={n:float(t.value) if t.value is not None else None for n,t in ts.items()},denominators={n:t.denominator for n,t in ts.items()},viability_accuracy=float(((v[k]>=0)==b[1][k].bool()).float().mean()),positive=int((b[1]==1).sum()),negative=int((b[1]==0).sum()),unknown=int((~k).sum()),TP=int(((v>=0)&(b[1]==1)).sum()),TN=int(((v<0)&(b[1]==0)).sum()),margin_overestimates=int(((m>b[2])&torch.isfinite(b[2])).sum()))
    before=evaluate(va)
    for ep in range(epochs):
        ts=terms(model,tr);loss=sum(t.value for t in ts.values() if t.value is not None);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
    grads={}
    for n in ('viability','margin','deadline'):
        model.zero_grad();t=terms(model,tr)[n];t.value.backward();grads[n]=float(sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None).sqrt())
    after=evaluate(va);torch.save(model.state_dict(),out/'weights.pt');(out/'labels.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));result=dict(scope='SCOPED_CURVED_FIXED_CANDIDATE_TASK_SCORES_NOT_GENERAL_SC',train_rows=len(tr[0]),validation_rows=len(va[0]),initial=before,final=after,training=evaluate(tr),gradient_norms=grads,certificate_sha256=file_sha(certpath),label_sha256=file_sha(out/'labels.jsonl'),formal_sc=False,full_joint_training_allowed=False,general_deferral_authorized=False);(out/'summary.json').write_text(json.dumps(result,indent=2));print(result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=120);a=p.parse_args();run(a.certificates,a.output,a.epochs)
