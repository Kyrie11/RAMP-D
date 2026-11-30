#!/usr/bin/env python3
"""Predeclared frozen residual diagnostics. No validation selection."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.factual_dataset import load_cache,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.start_residual import StartResidualAdapter,StartTimeResidualAdapter,start_time_target,start_time_support,start_support_nll,public_features,fixed_shrink
from rampd_core.learning.masked_losses import weak_motion_targets,weak_motion_bce,joint_nll,metric_sums
from rampd_core.learning.rea_encoder import damped_acceleration_baseline

def ap(score,y):
 s=torch.cat(score);t=torch.cat(y).bool();order=s.argsort(descending=True);s=s[order];t=t[order];end=torch.cat((s[:-1]!=s[1:],torch.ones(1,dtype=torch.bool)));tp=t.cumsum(0)[end];cnt=torch.arange(1,len(s)+1)[end];return float(((tp-torch.cat((torch.zeros(1,dtype=tp.dtype),tp[:-1])))*tp/cnt).sum()/t.sum()) if t.any() else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',required=True,type=Path);p.add_argument('--run',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--epochs',type=int,default=5);p.add_argument('--seed',type=int,default=7);p.add_argument('--replay-only',action='store_true');p.add_argument('--map-query',action='store_true');p.add_argument('--time-adapter',action='store_true');p.add_argument('--time-ablation',action='store_true');p.add_argument('--time-variant',choices=['all','endpoint','average','censored'],default='all');a=p.parse_args();a.time_adapter=a.time_adapter or a.time_ablation;torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
 sets,s=load_cache(a.cache);manifest=json.loads((a.cache/'manifest.json').read_text());r=json.loads((a.run/'training_report.json').read_text());cfg=r['settings'];w=a.run/'weights.pt'
 if file_sha(w)!=r['weights_sha256'] or manifest.get('base_manifest_sha256')!=r['cache_manifest_sha256']:raise ValueError('external cache ancestry/checkpoint mismatch')
 model=FactualJointModel(cfg['d'],cfg['modes'],cfg['neighbors'],**{k:cfg.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));model.eval().requires_grad_(False)
 @torch.no_grad()
 def collect(rows):
  data=[]
  for j in range(0,len(rows),4):
   b=collate(rows[j:j+4]);f=public_features(model,b,map_query=a.map_query);y,m=weak_motion_targets(b['inputs'],b['target'],b['valid']);dc=damped_acceleration_baseline(b['inputs']);f=f+(torch.stack((b['inputs']['history'][:,:,-1,3],b['inputs']['history'][:,:,-1,2]),-1),b['inputs']['dt'],b['candidate'],(b['inputs']['category'][...,0]>.5)&b['inputs']['actor_mask']) if a.time_adapter else f;data.append((f,b['target'],b['valid'],y,m,dc,b['inputs']['history'][:,:,-1,:2],b['inputs']['dt']))
  return data
 val=collect(sets['validation']);print('validation cached',len(val),flush=True)
 @torch.no_grad()
 def evaluate(data,fn):
  nll=0.;tot={};strata={};scores=[[],[]];ys=[[],[]];aux=[];auy=[];dca=0.
  for f,target,valid,y,m,dc,cur,dt in data:
   pred,logit=fn(f);cv=f[3];s=metric_sums(pred,target,valid,cv);nll+=float(joint_nll(pred,target,valid,family='radial_laplace'))*s['knots'];dca+=float((dc-target).norm(dim=-1)[valid].sum())
   for k,v in s.items():tot[k]=tot.get(k,0)+v
   xy=pred['xy'];top=xy[torch.arange(len(xy)),pred['logits'].argmax(-1)];err=(top-target).norm(dim=-1);ce=(cv-target).norm(dim=-1);sp=f[2];delta=(xy-cur[:,None,:,None]).norm(dim=-1).amax(-1);end=(xy[:,:,:,-1]-xy[:,:,:,-6]).norm(dim=-1)/(dt[:,-1]-dt[:,-6])[:,None,None]
   vote=torch.stack((delta>=.5,end<=sp[:,None]-1.),-1).float();q=(pred['logits'].softmax(-1)[:,:,None,None]*vote).sum(1)
   for j in range(2):scores[j].append(q[...,j][m[...,j]]);ys[j].append(y[...,j][m[...,j]])
   if logit is not None:aux.append(logit.sigmoid()[m[...,0]]);auy.append(y[...,0][m[...,0]])
   for k,mask in {'slow':sp<1,'moving':sp>=1,'start':m[...,0]&y[...,0],'hold':m[...,0]&~y[...,0]}.items():
    v=valid&mask[...,None];x=strata.setdefault(k,[0,0.,0.]);x[0]+=int(v.sum());x[1]+=float(err[v].sum());x[2]+=float(ce[v].sum())
  return dict(ADE=tot['top1_sum']/tot['knots'],joint_minADE=tot['joint_min_sum']/tot['knots'],FDE=tot['top1_fde_sum']/tot['actors'],CV=tot['cv_sum']/tot['knots'],DCA=dca/tot['knots'],radial_NLL=nll/tot['knots'],knots=tot['knots'],scenes=tot['scenes'],strata={k:dict(knots=v[0],ADE=v[1]/v[0],CV=v[2]/v[0]) for k,v in strata.items() if v[0]},start_vote_AP=ap(scores[0],ys[0]),decel_vote_AP=ap(scores[1],ys[1]),start_head_AP=ap(aux,auy) if aux else None)
 out={'scope':'FROZEN_FACTUAL_EXTERNAL_DIAGNOSTIC_NO_VALIDATION_SELECTION','weights_sha256':file_sha(w),'manifest_sha256':s['manifest_sha256'],'source_manifest_sha256':r['cache_manifest_sha256'],'seed':a.seed,'epochs':a.epochs,'prefix_causal_gate':True,'models':{}}
 out['models']['frozen']=evaluate(val,lambda f:(f[4],None));print('frozen',out['models']['frozen'],flush=True)
 if not a.replay_only:
  for c in (.2,.5):out['models'][f'shrink_{c}']=evaluate(val,lambda f:(fixed_shrink(f[2],f[3],f[4],c),None))
  train=collect(sets['training']);print('training cached',len(train),flush=True)
  for aux_weight,map_query in ([] if a.time_ablation else [(0.,False),(.1,False)]+([(.1,True)] if a.map_query else [])):
   torch.manual_seed(a.seed);m=StartResidualAdapter(cfg['d'],train[0][0][1].shape[-1],map_query=map_query);opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
   for ep in range(a.epochs):
    for ix in torch.randperm(len(train),generator=rng):
     f,t,v,y,mask,*_=train[ix];pred,logit=m(*f[:6]);loss=joint_nll(pred,t,v,family='radial_laplace');aux=weak_motion_bce(logit,y[...,0],mask[...,0]);loss=loss+aux_weight*aux if aux is not None else loss;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   k=f'gate_aux_{aux_weight}'+('_map' if map_query else '');out['models'][k]=evaluate(val,lambda f:m(*f[:6]));torch.save(m.state_dict(),a.output/f'{k}.pt');print(k,out['models'][k],flush=True)
  if a.time_adapter:
   for interval,censored in ([(False,False),(True,False),(True,True)] if a.time_ablation else [(False,False)]):
    variant='censored' if censored else 'average' if interval else 'endpoint'
    if a.time_variant not in ('all',variant):continue
    torch.manual_seed(a.seed);m=StartTimeResidualAdapter(cfg['d'],train[0][0][1].shape[-1],interval_average=interval);opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
    def call(f):return m(*f[:5],*f[6:])
    for ep in range(a.epochs):
     for ix in torch.randperm(len(train),generator=rng):
      f,t,v,y,mask,_,cur,_=train[ix];pred,lp=call(f);loss=joint_nll(pred,t,v,family='radial_laplace')
      if censored:
       eligible=(f[2]<.3)&f[-1];eligible=eligible.clone();eligible[:,0]=False;allowed,ok=start_time_support(cur,t,v,eligible);aux=start_support_nll(lp,allowed,ok)
      else:
       target,ok=start_time_target(cur,t,v,mask[...,0]&f[-1]);aux=torch.nn.functional.nll_loss(lp[ok],target[ok]) if ok.any() else None
      loss=loss+.1*aux if aux is not None else loss;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    def predict(f):
     pred,lp=call(f);return pred,(-torch.expm1(lp[...,0])).clamp(1e-6,1-1e-6).logit()
    name='start_time_integrated'+('_average' if interval else '')+('_censored' if censored else '');out['models'][name]=evaluate(val,predict);torch.save(m.state_dict(),a.output/(name+'.pt'));print(name,out['models'][name],flush=True)
 (a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
