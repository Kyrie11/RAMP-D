#!/usr/bin/env python3
"""Frozen checkpoint bridge regression on explicit CV ego queries, no teacher inputs."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.factual_dataset import load_cache,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.rea_encoder import motion_state_features
from rampd_core.learning.start_residual import StartTimeResidualAdapter,ResourceConditionedStartAdapter
from rampd_core.learning.causal_world_bridge import CausalWorldBridge

def run(a):
    torch.set_num_threads(1);torch.manual_seed(7);sets,s=load_cache(a.cache);manifest=json.loads((a.cache/'manifest.json').read_text());r=json.loads((a.run/'training_report.json').read_text());cfg=r['settings'];w=a.run/'weights.pt'
    if file_sha(w)!=r['weights_sha256'] or manifest.get('base_manifest_sha256')!=r['cache_manifest_sha256']:raise ValueError('cache ancestry')
    model=FactualJointModel(cfg['d'],cfg['modes'],cfg['neighbors'],**{k:cfg.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));model.eval().requires_grad_(False)
    raw_dim=motion_state_features(collate(sets['validation'][:1])['inputs']).shape[-1];old=StartTimeResidualAdapter(cfg['d'],raw_dim,interval_average=True);old.load_state_dict(torch.load(a.adapter,weights_only=True,map_location='cpu'));new=ResourceConditionedStartAdapter(cfg['d'],raw_dim)
    # Transfer trained factual adapter exactly, with new context columns zero.
    sd=old.state_dict();nd=new.state_dict()
    for k,v in sd.items():
        if k=='step.0.weight':nd[k].zero_();nd[k][:,:v.shape[1]]=v
        else:nd[k]=v
    new.load_state_dict(nd);bridge=CausalWorldBridge(model,new).eval();rows=[]
    with torch.no_grad():
      for f in sets['validation'][:a.limit]:
        b=collate([f]);x=b['inputs'];cur=x['history'][:,:,-1];dt=x['dt'];cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*dt[:,None,:,None];heading=torch.stack((cur[...,3],cur[...,2]),-1);candidate=torch.cat((cv[:,0],torch.atan2(cur[:,0,2],cur[:,0,3])[:,None,None].expand(1,dt.shape[1],1)),-1);ids=tuple(f['actor_ids']);worlds=tuple('mode_'+str(i) for i in range(model.modes));K=len(worlds);A=len(ids);vehicle=(x['category'][...,0]>.5)&x['actor_mask'];vehicle[:,0]=False
        # Only the previous predicted state is used. Leader relation is a
        # geometric proxy, not established lane membership. Other context unknown.
        def provider(req,p,v):
            rel=p[:,:,None,:,:]-p[:,:,:,None,:];along=(rel*heading[:,None,:,None]).sum(-1);cross=rel[...,0]*(-heading[:,None,:,None,1])+rel[...,1]*heading[:,None,:,None,0];dist=along.masked_fill((along<=0)|(cross.abs()>2),torch.inf);gap,ix=dist.min(-1);known=torch.isfinite(gap);lead_v=v.gather(2,ix[...,None].expand(1,K,A,2));vals=p.new_zeros((1,K,A,6));mask=torch.zeros_like(vals,dtype=torch.bool);vals[...,1]=torch.where(known,gap/60,0);vals[...,3]=torch.where(known,(lead_v*heading[:,None]).sum(-1)/10,0);mask[...,1]=known;mask[...,3]=known;return req,vals,mask
        z=model.encode_scene(x);base=model.decode_candidate(x,z,candidate);ref,_=old(z,motion_state_features(x),cur[...,4:6].norm(dim=-1),cv,base,heading,dt,candidate,vehicle)
        begin=time.perf_counter();q=bridge(x,candidate,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=provider,cutoff=f['context']['decision_time_s']);elapsed=time.perf_counter()-begin
        c=candidate.clone();c[:,dt.shape[1]//2:,:2]+=10;qq=bridge(x,c,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=provider,cutoff=f['context']['decision_time_s']);h=dt.shape[1]//2
        error=float((q['xy'][:,:,1:]-ref['xy'][:,:,1:]).abs().max()) if A>1 else 0.;prefix=float((q['xy'][...,:h,:]-qq['xy'][...,:h,:]).abs().max());assert error<2e-5 and prefix<2e-5 and torch.equal(q['logits'],base['logits'])
        rows.append(dict(scene_id=f['scenario_id'],actors=A,max_transfer_error=error,max_prefix_error=prefix,context_known=int(q['context_known'].sum()),elapsed_s=elapsed))
    a.output.mkdir(parents=True,exist_ok=False);out=dict(scope='FROZEN_FACTUAL_BRIDGE_TRANSFER_NO_RESOURCE_TRAINING',scenes=len(rows),weights_sha256=file_sha(w),adapter_sha256=file_sha(a.adapter),rows=rows,formal_sc=False,real_resource_gain_proved=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);a=p.parse_args();run(a)
