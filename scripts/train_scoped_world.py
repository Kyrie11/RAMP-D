#!/usr/bin/env python3
"""Shared-mode declared public world training pilot, NOT full REA/SC.
Exact source replay gates all labels. 1-D progress density, marked marginals,
geometry-derived soft occupancy and matched initial-prefix marginal response.
"""
import argparse,sys,json,math,shutil
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from torch import nn
from audit_joint_transition_labels import audit
from train_public_marked_grid import data
from rampd_core.datasets.joint_response_reference import IDS
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.supervision_objectives import causal_response_term

class World(nn.Module):
    def __init__(self,D,H,K=3):
        super().__init__();self.H=H;self.K=K;self.enc=nn.Sequential(nn.Linear(D,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU());self.prior=nn.Linear(64,K);self.motion=nn.Linear(64,K*4*H);self.event=nn.Linear(64,K*(1+3*H));self.observation=nn.Linear(64,K*(1+3*H))
    def forward(self,x,initial):
        z=self.enc(x);w=self.prior(z).log_softmax(-1);s=initial[:,None,:,None]+self.motion(z).reshape(-1,self.K,4,self.H).sigmoid().cumsum(-1);s=s.clamp_max(45.)
        def marked(head):return torch.logsumexp(w[...,None]+head(z).reshape(-1,self.K,1+3*self.H).log_softmax(-1),1)
        p=w.exp();soft=((s+8)*4).sigmoid()*((20-s)*4).sigmoid();occ=(p[:,:,None,None]*soft).sum(1)
        exact=(p[:,:,None,None]*((s>=-8)&(s<=20))).sum(1)
        return s,w,marked(self.event),marked(self.observation),occ,exact

def load(source,split,runs):
    x,marks,_,_,H=data(source,split);initial=[];future=[];occ=[];pairs={}
    for i,line in enumerate((source/f'{split}.jsonl').open()):
        q=json.loads(line);r=runs[q['source_run_digest']];k=q['cutoff_tick'];fr=r['frames'];initial.append([fr[k]['state'][j] for j in IDS]);future.append([[fr[k+h]['state'][j] for h in range(1,H+1)] for j in IDS]);occ.append(q['targets']['occupancy'])
        if k==0:
            key=(r['family'],r['ack'],r.get('initial_ack',0),tuple(r['release']),tuple(r['reaction']),r['green'],r['steps']);pairs.setdefault(key,{})[r['wait']]=i
    if any(set(p)!={0,8} for p in pairs.values()):raise ValueError('unmatched initial pairs')
    return (x,torch.tensor(initial,dtype=torch.float32),torch.tensor(future,dtype=torch.float32),marks,torch.tensor(occ,dtype=torch.bool).transpose(1,2)),torch.tensor([[p[0],p[8]] for p in pairs.values()]),H

def terms(model,b):
    x,initial,y,mark,occ=b;s,w,e,o,p,exact=model(x,initial)
    # Exclude ego from the motion term (candidate ego is not a target of other-actor prediction).
    nll=-torch.logsumexp(w-(s[:,:,1:]-y[:,None,1:]).abs().sum((2,3))-3*model.H*math.log(2),1).mean()/(3*model.H)
    ev=nn.functional.nll_loss(e,mark[:,0]);ob=nn.functional.nll_loss(o,mark[:,1]);oc=nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),occ.float());mean=(w.exp()[:,:,None,None]*s).sum(1)
    return dict(joint_progress=nll,event=ev,observation=ob,occupancy=oc),dict(mean=mean,exact=exact,soft=p,top=s[torch.arange(len(s)),w.argmax(-1)])
def paired(model,b,pairs):
    a,c=(tuple(t[idx] for t in b) for idx in pairs.T);_,pa=terms(model,a);_,pb=terms(model,c)
    # Same public initial prefix, matched external configurations. Marginal mean
    # difference, not latent mode-ID matching or exact individual counterfactual.
    x,y=pa['mean'][:,1:],pb['mean'][:,1:];u,v=a[2][:,1:],c[2][:,1:];m=torch.ones_like(x,dtype=torch.bool)
    return causal_response_term(torch.stack((x,torch.zeros_like(x)),-1),torch.stack((y,torch.zeros_like(y)),-1),torch.stack((u,torch.zeros_like(u)),-1),torch.stack((v,torch.zeros_like(v)),-1),m,m).value

def evaluate(model,b,pairs):
    with torch.no_grad():
        t,r=terms(model,b);return dict(**{k:float(v) for k,v in t.items()},causal=float(paired(model,b,pairs)),ADE=float((r['top'][:,1:]-b[2][:,1:]).abs().mean()),geometry_Brier=float((r['exact']-b[4].float()).square().mean()),soft_geometry_gap=float((r['soft']-r['exact']).abs().mean()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--audit-receipt',type=Path);a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(7);a.output.mkdir(parents=True,exist_ok=False)
    if a.audit_receipt is None:audit(a.source,a.output/'audit')
    else:
        g=json.loads(a.audit_receipt.read_text())
        if g.get('status')!='DECLARED_LABEL_REPLAY_PASS' or g.get('domain')!='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE' or g.get('formal_sc') is not False or g.get('real_world_training_allowed') is not False or g.get('files')!={n:file_sha(a.source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}:raise ValueError('protocol audit receipt mismatch')
        (a.output/'audit').mkdir();shutil.copyfile(a.audit_receipt,a.output/'audit/summary.json')
    runs={r['digest']:r for r in map(json.loads,(a.source/'source_runs.jsonl').open())};tr,pt,H=load(a.source,'training',runs);va,pv,H2=load(a.source,'validation',runs);assert H==H2
    model=World(tr[0].shape[1],H);opt=torch.optim.AdamW(model.parameters(),lr=.003);before=evaluate(model,va,pv);grads={};updates=0
    for ep in range(a.epochs):
        for idx in torch.randperm(len(tr[0])).split(512):
            t,_=terms(model,tuple(v[idx] for v in tr));loss=sum(t.values());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();updates+=1
        opt.zero_grad();l=paired(model,tr,pt);(.2*l).backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();updates+=1
    for k in ('joint_progress','event','observation','occupancy','causal'):
        model.zero_grad();t,_=terms(model,tuple(v[:64] for v in tr));loss=paired(model,tr,pt[:16]) if k=='causal' else t[k];loss.backward();grads[k]=float(sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None).sqrt());assert math.isfinite(grads[k])
    after=evaluate(model,va,pv);torch.save(model.state_dict(),a.output/'weights.pt');r=dict(scope='DECLARED_PUBLIC_SHARED_MODE_AUXILIARY_PILOT_NOT_PROTOCOL_CONSISTENT_FULL_DECODER',training_rows=len(tr[0]),validation_rows=len(va[0]),training_pairs=len(pt),validation_pairs=len(pv),updates=updates,initial=before,final=after,gradient_norms=grads,active=['joint_progress','event','occupancy','observation','causal'],inactive=['viability','margin','deadline'],source_hashes={n:file_sha(a.source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')},formal_sc=False,full_joint_training_allowed=False);(a.output/'summary.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':main()
