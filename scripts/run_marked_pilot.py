#!/usr/bin/env python3
"""Source-rebuilt independent marked event/observation and occupancy experiments."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.shared_resource_labels import declared_marked_model_rows,SIGNAL
from rampd_core.datasets.shared_resource_scenario import simulate,ROSTER
from rampd_core.learning.marked_transition import MarkedTransition,ProgressOccupancy,marked_target,marginal_time
from rampd_core.learning.relation_context import RelationPilot

def ap(s,t):
 s=s.flatten();t=t.flatten().bool();o=s.argsort(descending=True);s=s[o];t=t[o];e=torch.cat((s[:-1]!=s[1:],torch.ones(1,dtype=torch.bool)));tp=t.cumsum(0)[e];n=torch.arange(1,len(s)+1)[e];return float(((tp-torch.cat((torch.zeros(1,dtype=tp.dtype),tp[:-1])))*tp/n).sum()/t.sum()) if t.any() else None

def build(hide=False):
 data={k:[] for k in ('train','matched','shift')};runs=[]
 for seed in range(9):
  for green,clear in ((12,2),(16,3),(20,2)) if seed<6 else ((12,2),(16,3),(20,2),(24,4)):
   for wait,ack,delay in [(0,1,None),(12,3,{'e':3,'a':0,'b':2,'c':1})]:
    run=simulate(seed=seed,green_ticks=green,clearance_ticks=clear,ego_wait_ticks=wait,ack_delay_ticks=ack,release_delays=delay);runs.append(run);split='training' if seed<6 else 'validation';key='train' if seed<6 else 'shift' if green==24 else 'matched';data[key].extend(declared_marked_model_rows(run,split=split,public_protocol=not hide))
 return data,runs

def tensor(rows):
 from rampd_core.datasets.split_manifest import canonical_digest
 for r,q,p in rows:
  if q['schema']!='rampd.declared_marked_model.v1' or q['model_training_allowed'] is not (r['split']=='training') or q['real_world_training_allowed'] is not False or any(q['formal_heads'].values()) or q['training_allowed'] is not False or q['relation_digest']!=r['digest'] or q['progress_target']!=p or q['digest']!=canonical_digest({k:v for k,v in q.items() if k!='digest'}):raise ValueError('marked model authorization')
 r,q,p=zip(*rows);x=torch.tensor([v['tokens'] for v in r]).float();m=torch.tensor([v['available'] for v in r]).bool();H=r[0]['horizon'];y={}
 for h,mark in [('event','event_next_direction'),('observation','observation_next_permit')]:
  t=torch.tensor([v[h+'_time'] for v in q]);c=torch.tensor([SIGNAL[v[mark]] if v['mark_valid'][h] else -1 for v in q]);y[h]=marked_target(t,c,H)
 y['occupancy']=torch.tensor([v['targets']['occupancy'] for v in r]).float();y['current']=torch.tensor([v['public_current_occupancy'] for v in r]).bool();y['cv']=torch.tensor([v['cv_geometry'] for v in r]).float();y['path']=torch.tensor(p).float();return x,m,y

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--epochs',type=int,default=15);p.add_argument('--seed',type=int,default=7);p.add_argument('--hide-protocol',action='store_true');a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False);raw,runs=build(a.hide_protocol);sets={k:tensor(v) for k,v in raw.items()};x,m,y=sets['train'];H=y['occupancy'].shape[1];reports={};N=1+3*H
 def keys(x):
  q=x[:,0,3];return list(zip(q[:,:3].argmax(-1).tolist(),(q[:,3]*40).round().long().div(4,rounding_mode='floor').tolist(),(q[:,4]*40).round().long().tolist(),(q[:,5]*8).round().long().tolist()))
 def markmetrics(logp,t):
  tm=marginal_time(logp,H);true_t=torch.where(t==0,0,(t-1)//3+1);pos=t>0;cond=tm[:,1:].softmax(-1);med=(cond.cumsum(-1)<.5).sum(-1)+1;mode=cond.argmax(-1)+1;row=torch.arange(len(t))[pos];tt=true_t[pos]-1;mark=(t[pos]-1)%3;return dict(NLL=float(nn.functional.nll_loss(logp,t)),time_NLL=float(nn.functional.nll_loss(tm,true_t)),change_AP=ap(1-tm[:,0].exp(),pos),conditional_median_MAE=float((med[pos]-true_t[pos]).abs().float().mean()),conditional_mode_MAE=float((mode[pos]-true_t[pos]).abs().float().mean()),mark_accuracy_at_true_time=float((logp[:,1:].reshape(-1,H,3)[row,tt].argmax(-1)==mark).float().mean()),joint_accuracy=float((logp.argmax(-1)==t).float().mean()),positive_count=int(pos.sum()))
 def occmetrics(l,t,cur,path=None,truth=None):
  prob=l.sigmoid();out=dict(BCE=float(nn.functional.binary_cross_entropy_with_logits(l,t)),change_AP=ap(torch.where(cur[:,None],1-prob,prob),t.bool()!=cur[:,None]),accuracy=float(((l>=0)==t.bool()).float().mean()))
  if path is not None:out.update(progress_ADE=float((path-truth).abs().mean()),geometry_accuracy=float((((path>=-8)&(path<=20))==t.bool()).float().mean()))
  return out
 from torch import nn
 for h in ('event','observation'):
  global_count=torch.bincount(y[h],minlength=N).float()+1;d={};fallback={}
  for k,t in zip(keys(x),y[h]):d.setdefault(k,torch.ones(N))[t]+=1;fallback.setdefault(k[:2],torch.ones(N))[t]+=1
  reports[h]={}
  for name in ('matched','shift'):
   v,_,t=sets[name];p=torch.stack([d.get(k,fallback.get(k[:2],global_count)) for k in keys(v)]).log().log_softmax(-1);reports[h].setdefault('histogram',{})[name]=markmetrics(p,t[h])
  for variant,factor in [('flat',True),('gated',True),('gated',False)]:
   torch.manual_seed(a.seed);model=MarkedTransition(H,variant,factor);opt=torch.optim.AdamW(model.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
   for _ in range(a.epochs):
    for ix in torch.randperm(len(x),generator=rng).split(256):
     l=model(x[ix],m[ix]);loss=nn.functional.nll_loss(l,y[h][ix]);opt.zero_grad();loss.backward();opt.step()
   k=f'{variant}_{"factor" if factor else "joint"}';reports[h][k]={}
   with torch.no_grad():
    for name in ('matched','shift'):
     v,b,t=sets[name];reports[h][k][name]=markmetrics(model(v,b),t[h])
   torch.save(model.state_dict(),a.output/f'{h}_{k}.pt');print(h,k,reports[h][k],flush=True)
 reports['occupancy']={}
 for name in ('matched','shift'):
  _,_,t=sets[name];reports['occupancy'].setdefault('CV',{})[name]=occmetrics((.02+.96*t['cv']).logit(),t['occupancy'],t['current'])
 for variant in ('direct','geometry','geometry_bce'):
  torch.manual_seed(a.seed);model=RelationPilot(H,'occupancy','gated') if variant=='direct' else ProgressOccupancy(H);opt=torch.optim.AdamW(model.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
  for _ in range(a.epochs):
   for ix in torch.randperm(len(x),generator=rng).split(256):
    if variant=='direct':l,_=model(x[ix],m[ix]);loss=nn.functional.binary_cross_entropy_with_logits(l,y['occupancy'][ix])
    else:
     pos,l=model(x[ix],m[ix]);loss=nn.functional.smooth_l1_loss(pos,y['path'][ix])+(nn.functional.binary_cross_entropy_with_logits(l,y['occupancy'][ix]) if variant=='geometry_bce' else 0.)
    opt.zero_grad();loss.backward();opt.step()
  reports['occupancy'][variant]={}
  with torch.no_grad():
   for name in ('matched','shift'):
    v,b,t=sets[name];pos=None
    if variant=='direct':l,_=model(v,b)
    else:pos,l=model(v,b)
    reports['occupancy'][variant][name]=occmetrics(l,t['occupancy'],t['current'],pos,t['path'])
  torch.save(model.state_dict(),a.output/f'occupancy_{variant}.pt');print(variant,reports['occupancy'][variant],flush=True)
 (a.output/'summary.json').write_text(json.dumps(dict(scope='DECLARED_ONLY_NO_FORMAL_OR_REAL_AUTHORIZATION',marked_model_labels_source_replayed=True,seed=a.seed,epochs=a.epochs,rows={k:len(v) for k,v in raw.items()},results=reports),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
