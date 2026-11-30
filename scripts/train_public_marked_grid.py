#!/usr/bin/env python3
"""Declared public-only marked heads on independent initial ACK grid.
No selected-world identity, actual command, other receipts, or reaction truth
in features. Entire family splits, fixed training budget, no validation selection.
"""
import argparse,json,sys,math,time
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.marked_transition import protocol_marked_log_probs,marginal_time

def data(root,split):
    x=[];ys=[];keys=[];groups=[];H=None
    for line in (root/(split+'.jsonl')).open():
        r=json.loads(line)
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or r['split']!=split or r['model_training_allowed']!=(split=='training') or r['real_world_training_allowed'] or r['formal_sc']:raise ValueError('label source/domain')
        if (r['family']<6)!=(split=='training'):raise ValueError('family split')
        h=r['horizon'];H=h if H is None else H
        if h!=H:raise ValueError('horizon')
        inp=r['inputs'];hist=inp['public_history'];signal=hist[-1]['ego_signal'];age=0
        for frame in reversed(hist):
            if frame['ego_signal']!=signal:break
            age+=1
        v=[]
        for frame in hist:
            v.extend([p/45 for p in frame['progress']]+[float(frame['ego_signal']==q) for q in (None,'A','B')]+[1.])
        v=[0.]*(64-len(v))+v+[r['cutoff_tick']/120,inp['green_ticks']/20,inp['candidate_ego_wait']/8]
        x.append(v);ys.append([r['targets']['command_mark'],r['targets']['observation_mark']]);keys.append((signal,age));groups.append((r['family'],inp['candidate_ego_wait'],r['cutoff_tick'],tuple(v)))
    return torch.tensor(x),torch.tensor(ys),keys,groups,H

def metrics(p,y,H,amb):
    lp=p.clamp_min(1e-12).log();t=0+(y>0).long()*(1+(y-1)//3).clamp_min(0);tp=marginal_time(lp,H).exp();i=torch.arange(len(y));change=(y>0).float();v=1-p[:,0];valid=y>0;pred=(tp[:,1:]*torch.arange(1,H+1)).sum(-1)/tp[:,1:].sum(-1).clamp_min(1e-12);loss=-lp[i,y]
    return dict(joint_NLL=float(loss.mean()),ambiguous_NLL=float(loss[amb].mean()) if amb.any() else None,time_NLL=float(-tp[i,t].clamp_min(1e-12).log().mean()),change_Brier=float((v-change).square().mean()),change_time_MAE_ticks=float((pred[valid]-t[valid]).abs().mean()),joint_accuracy=float((p.argmax(-1)==y).float().mean()),ambiguous_rows=int(amb.sum()))

def run(root,out,seed,epochs,audit):
    gate=json.loads(audit.read_text())
    if gate.get("status")!="DECLARED_LABEL_REPLAY_PASS" or gate.get("domain")!="DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE" or gate.get("formal_sc") is not False or gate.get("real_world_training_allowed") is not False or gate.get("files")!={n:file_sha(root/n) for n in ("source_runs.jsonl","training.jsonl","validation.jsonl")}:raise ValueError("declared replay binding required")
    torch.set_num_threads(1);torch.manual_seed(seed);out.mkdir(parents=True,exist_ok=False);x,y,key,_,H=data(root,'training');v,t,kv,g,H2=data(root,'validation');assert H==H2;result={}
    for j,head in enumerate(('event','observation')):
        groups=defaultdict(set)
        for q,label in zip(g,t[:,j].tolist()):groups[q].add(label)
        amb=torch.tensor([len(groups[q])>1 for q in g]);d=defaultdict(lambda:torch.ones(1+3*H));base=torch.ones(1+3*H)
        for k,label in zip(key,y[:,j].tolist()):d[k][label]+=1;base[label]+=1
        p=torch.stack([d[k] if k in d else base for k in kv]);p=p/p.sum(-1,keepdim=True);res={'signal_age':metrics(p,t[:,j],H,amb)}
        for mode in ('direct','factor'):
            torch.manual_seed(seed);model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],48),torch.nn.SiLU(),torch.nn.Linear(48,32),torch.nn.SiLU(),torch.nn.Linear(32,1+3*H if mode=='direct' else 4*H));opt=torch.optim.AdamW(model.parameters(),lr=.003)
            def lp(z):
                l=model(z)
                return l.log_softmax(-1) if mode=='direct' else protocol_marked_log_probs(l[:,:H],l[:,H:].reshape(-1,H,3),torch.ones(len(z),H,3,dtype=torch.bool))
            for _ in range(epochs):
                for ids in torch.randperm(len(x)).split(512):
                    loss=torch.nn.functional.nll_loss(lp(x[ids]),y[ids,j]);opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():res[mode]=metrics(lp(v).exp(),t[:,j],H,amb)
            torch.save(model.state_dict(),out/f'{head}_{mode}.pt')
        result[head]=res
    q=dict(seed=seed,epochs=epochs,train_rows=len(x),validation_rows=len(v),horizon=H,audit_sha256=file_sha(audit),scope='DECLARED_PUBLIC_HISTORY_ONLY_NO_HIDDEN_FUTURE_INPUT',results=result,formal_sc=False,real_world_training_allowed=False);(out/'summary.json').write_text(json.dumps(q,indent=2));print(q)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--seed',type=int,default=7);p.add_argument('--epochs',type=int,default=8);a=p.parse_args();run(a.source,a.output,a.seed,a.epochs,a.audit)
