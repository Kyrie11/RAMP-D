#!/usr/bin/env python3
"""Search feedback experiment: train on actual Native certificate discovery,
held out geometry families, measure full checked costs and first authorization.
UNKNOWN is not physical infeasible; it is failure to discover a certificate
with this fixed verifier/attempt. No change to independent full support.
"""
import argparse,copy,json,math,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np,torch
from torch import nn
from rampd_core.curved_branch_reference import INITIAL,WORLDS,ROAD,GEOM,verify_path
from rampd_core.continuous_resource_contract import resource_specs
from rampd_core.rolling_curve_planner import select_verified
from rampd_core.learning.resource_search_value import adaptive_bundle_cell
from rampd_core.learning.public_cell_order import compatible_cell_order
from probe_continuous_resource_bridge import nominal_samples
from probe_rolling_curve_planner import candidates

def tasks(n,seed,*,stratified=False):
 rng=random.Random(seed)
 for k in range(n):
  W=copy.deepcopy(WORLDS);receipt=rng.choice([1,2]);x=rng.uniform(9.,12.9);y1=rng.uniform(.82,1.5);y2=rng.uniform(.82,1.5)
  if stratified:
   if k%3==0:x=rng.uniform(11.9,12.9);y1,y2=rng.uniform(1.25,1.5),rng.uniform(1.25,1.5)
   elif k%3==1:x=rng.uniform(10.7,12.1);y1,y2=rng.uniform(.98,1.3),rng.uniform(.98,1.3)
  for w,z in W.items():
   z['obstacle']=[[x,x+1.0],[-2.5,-y1] if w=='upper' else [y2,2.5]];end=rng.choice(['3','25/8','105/32','7/2','4']) if not stratified or k%3==2 else rng.choice(['105/32','7/2','4']);z['resource_windows']=[dict(id='r1',x=[3.6,3.8],open='0',close='4'),dict(id='r2',x=[5.,5.5],open='0',close=end)]
  yield f'value:{seed}:{k}',receipt,W

def cell_features(W,bank,receipt):
 cache={p:nominal_samples([0,0,0,2,0,0],p,0) for p in bank};out={}
 def gap(a,b):return max(a[0]-b[1],b[0]-a[1])
 for w,z in W.items():
  sp=resource_specs(z,ROAD);ob=z['obstacle']
  for p,ss in cache.items():
   clear=min(max(gap(x,r) for x,r in zip(xy,ob)) for _,xy in ss);road=min(min(x[0]-r[0],r[1]-x[1]) for _,xy in ss for x,r in zip(xy,ROAD));viol=[];duration=[]
   for _,r,a,b in sp:
    ts=[t for t,xy in ss if max(gap(x,y) for x,y in zip(xy,r))<=0];viol.append(max([0.]+[max(float(a)-t,t-float(b)) for t in ts]));duration.append(len(ts)/len(ss))
   out[w,p]=[clear,road,*viol,*duration,receipt/4,*[u[1]*10 for u in p],sum(u[1]**2 for u in p)]
 return out

def bundles(W,bank,receipt,X):
 ids=tuple(W);groups={}
 for p in bank:groups.setdefault(p[:receipt],[]).append(p)
 for ps in groups.values():
  for p in ps:
   for q in ps:
    a,b=(ids[0],p),(ids[1],q);f=np.array([X[a],X[b]]);yield a,b,np.r_[f.min(0),f.max(0),f.mean(0)]

def run(out,ntrain,nval,*,stratified=False,seed_base=83001):
 torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);train=[];val=[];rows=[];bank=candidates(tuple(WORLDS));t0=time.perf_counter()
 for split,n,seed in [('training',ntrain,seed_base),('validation',nval,seed_base+1)]:
  for fam,receipt,W in tasks(n,seed,stratified=stratified):
   ref=select_verified(INITIAL,W,tuple(W),0,receipt,bank);verdict={(r['world'],tuple(tuple(u) for u in r['path'])):r['verdict'] for r in ref['records']};ft=time.perf_counter();X=cell_features(W,bank,receipt);feature_s=time.perf_counter()-ft;bt=time.perf_counter();bs=list(bundles(W,bank,receipt,X));bundle_s=time.perf_counter()-bt;label=[int(verdict.get(a)=='PASS' and verdict.get(b)=='PASS') for a,b,x in bs];d=dict(family=fam,receipt=receipt,W=W,ref=ref,X=X,bs=bs,labels=label,feature_s=feature_s,bundle_s=bundle_s);(train if split=='training' else val).append(d);rows.append(dict(family=fam,split=split,receipt=receipt,worlds=W,candidate_verdicts=ref['records'],bundle_targets=[dict(paths=[a[1],b[1]],certificate_discovered=y) for (a,b,x),y in zip(bs,label)]));print(fam,ref['status'],sum(label),flush=True)
 (out/'teacher.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));X=torch.tensor(np.stack([x for d in train for _,_,x in d['bs']]),dtype=torch.float32);Y=torch.tensor([y for d in train for y in d['labels']],dtype=torch.float32);mean=X.mean(0);scale=X.std(0,unbiased=False).clamp_min(.02);models=[]
 if not 0<Y.sum()<len(Y):raise ValueError('training labels require both classes')
 for seed in (7,17,27):
  torch.manual_seed(seed);net=nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,1));opt=torch.optim.AdamW(net.parameters(),lr=.005)
  for _ in range(100):
   loss=nn.functional.binary_cross_entropy_with_logits(net((X-mean)/scale).squeeze(-1),Y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
  models.append(net.eval());torch.save(dict(weights=net.state_dict(),mean=mean,scale=scale,scope='DECLARED_NATIVE_BUNDLE_DISCOVERY_ONLY'),out/f'bundle_{seed}.pt')
 metrics=[]
 for d in val:
  W=d['W'];receipt=d['receipt'];cells=[(w,p) for p in bank for w in W];X=d['X'];cheap={c:X[c][0]-10*max(X[c][2:4]) for c in cells}
  infer_start=time.perf_counter()
  with torch.no_grad():probs=torch.stack([m((torch.tensor(np.stack([x for _,_,x in d['bs']]),dtype=torch.float32)-mean)/scale).sigmoid().flatten() for m in models]).mean(0).tolist()
  # Score each cell by the best compatible bundle it participates in. The
  # adaptive selector tracks observed certificate progress per prefix.
  sc={c:0. for c in cells}
  for (a,b,_),v in zip(d['bs'],probs):sc[a]=max(sc[a],v);sc[b]=max(sc[b],v)
  infer_s=time.perf_counter()-infer_start
  for mode in ('fixed','cheap','learned_bundle','adaptive_bundle'):
   st=time.perf_counter();kw={}
   if mode=='cheap':kw['cell_order']=compatible_cell_order(W,bank,cheap,receipt)
   elif mode in ('learned_bundle','adaptive_bundle'):
    # bundle-level order, not independent best path per world
    order=[]
    for (a,b,_),v in sorted(zip(d['bs'],probs),key=lambda z:-z[1]):
     for c in (a,b):
      if c not in order:order.append(c)
    kw['cell_order']=order
    if mode=='adaptive_bundle':kw['feedback_selector']=lambda rem,p:adaptive_bundle_cell(rem,p,sc,tuple(W),receipt)
   r=select_verified(INITIAL,W,tuple(W),0,receipt,bank,max_checks=6,stop_on_first=True,**kw)
   if r['policy'] is not None and d['ref']['policy'] is None:raise AssertionError('reference disagreement')
   metrics.append(dict(family=d['family'],mode=mode,certified=r['policy'] is not None,reference=d['ref']['policy'] is not None,checks=r['calls'],integrations=r['integration_calls'],elapsed_s=time.perf_counter()-st,precompute_s=0. if mode=='fixed' else d['feature_s'] if mode=='cheap' else d['feature_s']+d['bundle_s']+infer_s,margin=r.get('margin'),reference_margin=d['ref'].get('best_certified_margin'),selection_work=r.get('selection_work')))
 report=dict(scope='ACTUAL_NATIVE_FIXED_VERIFIER_BUNDLE_CERTIFICATE_DISCOVERY_NOT_PHYSICAL_FEASIBILITY_OR_OPTIMALITY',training_families=ntrain,validation_families=nval,train_bundles=len(Y),train_positive=int(Y.sum()),validation_bundles=sum(len(d['labels']) for d in val),validation_positive=sum(sum(d['labels']) for d in val),validation_reference_certified=sum(d['ref']['policy'] is not None for d in val),rows=metrics,metrics={m:dict(certified=sum(r['certified'] for r in metrics if r['mode']==m),mean_checks=sum(r['checks'] for r in metrics if r['mode']==m)/nval,mean_integrations=sum(r['integrations'] for r in metrics if r['mode']==m)/nval,mean_search_s=sum(r['elapsed_s'] for r in metrics if r['mode']==m)/nval,mean_total_scoring_search_s=sum(r['elapsed_s']+r['precompute_s'] for r in metrics if r['mode']==m)/nval) for m in ('fixed','cheap','learned_bundle','adaptive_bundle')},stratified=stratified,seed_base=seed_base,note='total includes nominal cell features, bundle inference, sorting and Native search; not perception or candidate generation',elapsed_s=time.perf_counter()-t0,formal_sc=False,online_allowed=False,training_allowed=False)
 (out/'summary.json').write_text(json.dumps(report,indent=2));print(report['metrics'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--train',type=int,default=12);p.add_argument('--validation',type=int,default=8);p.add_argument('--stratified',action='store_true');p.add_argument('--seed-base',type=int,default=83001);a=p.parse_args();run(a.output,a.train,a.validation,stratified=a.stratified,seed_base=a.seed_base)
