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
from rampd_core.learning.world_context import RegionContext,ClosureHypothesis,context_only_training
from rampd_core.datasets.split_manifest import canonical_digest
import math

def run(a):
    torch.set_num_threads(1);torch.manual_seed(7);sets,s=load_cache(a.cache);manifest=json.loads((a.cache/'manifest.json').read_text());r=json.loads((a.run/'training_report.json').read_text());cfg=r['settings'];w=a.run/'weights.pt'
    if file_sha(w)!=r['weights_sha256']:raise ValueError('checkpoint hash')
    same_cache=manifest.get('base_manifest_sha256')==r['cache_manifest_sha256'] or s['manifest_sha256']==r['cache_manifest_sha256']
    if not same_cache and not a.independent_cache:raise ValueError('cache ancestry; explicitly opt into interface-only independent-cache probe')
    model=FactualJointModel(cfg['d'],cfg['modes'],cfg['neighbors'],**{k:cfg.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));model.eval().requires_grad_(False)
    raw_dim=motion_state_features(collate(sets['validation'][:1])['inputs']).shape[-1];old=StartTimeResidualAdapter(cfg['d'],raw_dim,interval_average=True);old.load_state_dict(torch.load(a.adapter,weights_only=True,map_location='cpu'));new=ResourceConditionedStartAdapter(cfg['d'],raw_dim)
    # Transfer trained factual adapter exactly, with new context columns zero.
    sd=old.state_dict();nd=new.state_dict()
    for k,v in sd.items():
        if k=='step.0.weight':nd[k].zero_();nd[k][:,:v.shape[1]]=v
        else:nd[k]=v
    new.load_state_dict(nd);bridge=CausalWorldBridge(model,new).eval();rows=[]
    geo={}
    if a.geometry:
        for line in a.geometry.open():
            g=json.loads(line)
            if g["digest"]!=canonical_digest({k:v for k,v in g.items() if k!="digest"}):raise ValueError("geometry digest")
            if g["scenario_id"] in geo:raise ValueError("duplicate geometry")
            geo[g["scenario_id"]]=g
    with torch.no_grad():
      for f in [r for r in sets[a.split] if not a.geometry or r['scenario_id'] in geo][:a.limit]:
        b=collate([f]);x=b['inputs'];cur=x['history'][:,:,-1];dt=x['dt'];cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*dt[:,None,:,None];heading=torch.stack((cur[...,3],cur[...,2]),-1);candidate=torch.cat((cv[:,0],dt[...,None]),-1);ids=tuple(f['actor_ids']);worlds=tuple('mode_'+str(i) for i in range(model.modes));K=len(worlds);A=len(ids);vehicle=(x['category'][...,0]>.5)&x['actor_mask'];vehicle[:,0]=False
        # Only the previous predicted state is used. Leader relation is a
        # geometric proxy, not established lane membership. Other context unknown.
        def provider(req,p,v):
            rel=p[:,:,None,:,:]-p[:,:,:,None,:];along=(rel*heading[:,None,:,None]).sum(-1);cross=rel[...,0]*(-heading[:,None,:,None,1])+rel[...,1]*heading[:,None,:,None,0];dist=along.masked_fill((along<=0)|(cross.abs()>2),torch.inf);gap,ix=dist.min(-1);known=torch.isfinite(gap);lead_v=v.gather(2,ix[...,None].expand(1,K,A,2));vals=p.new_zeros((1,K,A,6));mask=torch.zeros_like(vals,dtype=torch.bool);vals[...,1]=torch.where(known,gap/60,0);vals[...,3]=torch.where(known,(lead_v*heading[:,None]).sum(-1)/10,0);mask[...,1]=known;mask[...,3]=known;return req,vals,mask
        z=model.encode_scene(x);base=model.decode_candidate(x,z,candidate);ref,_=old(z,motion_state_features(x),cur[...,4:6].norm(dim=-1),cv,base,heading,dt,candidate,vehicle)
        begin=time.perf_counter();q=bridge(x,candidate,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=provider,cutoff=f['context']['decision_time_s']);elapsed=time.perf_counter()-begin
        c=candidate.clone();c[:,dt.shape[1]//2:,:2]+=10;qq=bridge(x,c,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=provider,cutoff=f['context']['decision_time_s']);h=dt.shape[1]//2
        error=float((q['xy'][:,:,1:]-ref['xy'][:,:,1:]).abs().max()) if A>1 else 0.;prefix=float((q['xy'][...,:h,:]-qq['xy'][...,:h,:]).abs().max());assert error<2e-5 and prefix<2e-5 and torch.equal(q['logits'],base['logits'])
        if f['scenario_id'] in geo and geo[f['scenario_id']]['resource_polygon']:
            g=geo[f['scenario_id']]
            if g['source_digest']!=f['source_digest'] or g['cutoff']!=f['context']['decision_time_s'] or g['split']!=f['split'] or not g.get('static_map_digest'):raise ValueError('geometry source mismatch')
            ex,ey=f['frame']['origin'];yaw=f['frame']['yaw'];co,si=math.cos(yaw),math.sin(yaw);poly=[(co*(px-ex)+si*(py-ey),-si*(px-ex)+co*(py-ey)) for px,py in g['resource_polygon']]
            def region():return RegionContext(scene_id=f['scenario_id'],actor_ids=ids,cutoff=f['context']['decision_time_s'],polygon=poly,worlds=[ClosureHypothesis(w,.4,2.2,.2+.4*j) for j,w in enumerate(worlds)],heading=heading,actor_mask=x['actor_mask'],dimensions=cur[...,6:8])
            rg=region();qg=bridge(x,candidate,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=rg,cutoff=f['context']['decision_time_s']);rg2=region();qg2=bridge(x,c,scene_id=f['scenario_id'],actor_ids=ids,world_ids=worlds,context_step=rg2,cutoff=f['context']['decision_time_s']);assert torch.allclose(qg['xy'],q['xy'],atol=2e-5,rtol=0) and torch.allclose(qg['xy'][...,:h,:],qg2['xy'][...,:h,:],atol=2e-5,rtol=0) and rg.audit[:h]==rg2.audit[:h]
            region_info=dict(known_by_channel=qg['context_known'].sum((0,1,2,3)).tolist(),identity_error=float((qg['xy']-q['xy']).abs().max()),prefix_error=float((qg['xy'][...,:h,:]-qg2['xy'][...,:h,:]).abs().max()),audit=rg.audit)
            # Expand the learned modes with two protocol alternatives each. No
            # fixed one-to-one identification between mode and delay is needed.
            expanded=tuple(f'{w}:delay{j}' for w in worlds for j in (0,1));ix=[i for i in range(K) for j in (0,1)];cp=dt.new_full((2*K,),-math.log(2.))
            er=RegionContext(scene_id=f['scenario_id'],actor_ids=ids,cutoff=f['context']['decision_time_s'],polygon=poly,worlds=[ClosureHypothesis(w,.4,2.2,.2+.8*(j%2)) for j,w in enumerate(expanded)],heading=heading,actor_mask=x['actor_mask'],dimensions=cur[...,6:8]);qe=bridge(x,candidate,scene_id=f['scenario_id'],actor_ids=ids,world_ids=expanded,context_step=er,cutoff=f['context']['decision_time_s'],mode_indices=ix,conditional_log_prior=cp)
            mass=qe['logits'].softmax(-1).reshape(1,K,2).sum(-1);mass_err=float((mass-q['logits'].softmax(-1)).abs().max());expanded_error=float((qe['xy']-q['xy'].repeat_interleave(2,dim=1)).abs().max());assert mass_err<1e-6 and expanded_error<2e-5
            region_info.update(expanded_worlds=2*K,mode_mass_error=mass_err,expanded_identity_error=expanded_error)
        else:region_info=None
        rows.append(dict(region=region_info,scene_id=f['scenario_id'],actors=A,max_transfer_error=error,max_prefix_error=prefix,context_known=int(q['context_known'].sum()),elapsed_s=elapsed))
    if not rows or (a.geometry and not any(r['region'] for r in rows)):raise ValueError('no matched region rows')
    a.output.mkdir(parents=True,exist_ok=False);out=dict(scope='FROZEN_FACTUAL_BRIDGE_TRANSFER_NO_RESOURCE_TRAINING',scenes=len(rows),weights_sha256=file_sha(w),adapter_sha256=file_sha(a.adapter),rows=rows,cache_ancestry_matches=same_cache,split=a.split,formal_sc=False,real_resource_gain_proved=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--geometry',type=Path);p.add_argument('--split',choices=['training','validation'],default='validation');p.add_argument('--independent-cache',action='store_true');a=p.parse_args();run(a)
