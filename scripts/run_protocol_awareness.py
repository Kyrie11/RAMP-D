#!/usr/bin/env python3
"""Mechanistic public-prefix baseline and separately learned observed-release proxy."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from run_marked_pilot import build,tensor,ap
from rampd_core.datasets.public_protocol_reference import prefix_reference,public_frame
from rampd_core.datasets.shared_resource_scenario import ROSTER
from rampd_core.learning.marked_transition import AwarenessProxyHead,marginal_time

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--epochs',type=int,default=15);p.add_argument('--seed',type=int,default=7);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
 raw,runs=build();lookup={r['digest']:r for r in runs};sets={k:tensor(v) for k,v in raw.items()};labels={};preds={};prior={}
 for name,rows in raw.items():
  y=[];ego=[];ref=[]
  for r,q,_ in rows:
   run=lookup[r['run_digest']];k=r['tick'];f=run['frames'][k];y.append(q['observed_release_proxy']);ego.append([int(f['public']['e']['signal']==ROSTER[i]) for i in ROSTER]);
   if name!='train':ref.append(prefix_reference([public_frame(g) for g in run['frames'][:k+1]],public_green=run['green_ticks'],public_clear=run['clearance_ticks']))
  labels[name]=torch.tensor(y).float()[:,1:];prior[name]=torch.tensor(ego).float()[:,1:];preds[name]=ref
 def binary(p,y):
  return dict(BCE=float(nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y)),Brier=float((p-y).square().mean()),AP=ap(p,y),accuracy=float(((p>=.5)==y.bool()).float().mean()))
 report=dict(scope='DECLARED_PUBLIC_PREFIX_ORACLE_NOT_REAL_OR_FORMAL',latent_hypotheses=2,results={})
 for name in ('matched','shift'):
  ref=preds[name];x,m,t=sets[name];ok=torch.tensor([v is not None for v in ref]);report['results'][name]={'prefix_reference_coverage':float(ok.float().mean()),'support_sizes':{str(n):sum(v is not None and v['support_count']==n for v in ref) for n in (1,2)}};good=[v for v in ref if v is not None]
  for h in ('event','observation'):
   p=torch.tensor([v[h] for v in good]);y=t[h][ok];truth=p[torch.arange(len(y)),y];tm=marginal_time(p.clamp_min(1e-30).log(),8).exp();pos=y>0;report['results'][name][h]=dict(outside_support=int((truth==0).sum()),NLL=float(-truth.log().mean()) if (truth>0).all() else None,change_AP=ap(1-tm[:,0],pos),joint_accuracy=float((p.argmax(-1)==y).float().mean()))
  po=torch.tensor([v['occupancy'] for v in good]);report['results'][name]['occupancy']=binary(po,t['occupancy'][ok]);pa=torch.tensor([v['awareness'] for v in good])[:,1:];report['results'][name]['awareness_reference']=binary(pa,labels[name][ok]);report['results'][name]['awareness_ego_proxy']=binary(.02+.96*prior[name],labels[name]);report['results'][name]['discordant_actor_ticks']=int((prior[name]!=labels[name]).sum())
 x,m,_=sets['train'];y=labels['train']
 for variant in ('flat','gated'):
  torch.manual_seed(a.seed);model=AwarenessProxyHead(8,variant);opt=torch.optim.AdamW(model.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
  for _ in range(a.epochs):
   for ix in torch.randperm(len(x),generator=rng).split(256):
    l=model(x[ix],m[ix])[:,1:];loss=nn.functional.binary_cross_entropy_with_logits(l,y[ix]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   for name in ('matched','shift'):
    x2,m2,_=sets[name];p=model(x2,m2)[:,1:].sigmoid();r=binary(p,labels[name]);bad=prior[name]!=labels[name];r['discordance_accuracy']=float(((p[bad]>=.5)==labels[name][bad].bool()).float().mean()) if bad.any() else None;report['results'][name]['awareness_'+variant]=r
  torch.save(model.state_dict(),a.output/f'awareness_{variant}.pt')
 (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
