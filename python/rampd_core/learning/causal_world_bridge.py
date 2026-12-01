"""Incremental candidate-conditioned motion proposal bridge.
Uses frozen FactualJointModel and ResourceConditionedStartAdapter weights.
The caller supplies a hypothesized protocol/geometry state transition, not a
realized future label. This interface is not a proof of support completeness.
Single scene, fixed mode roster, explicit previous-step state; no O(H^2)
recomputation of the adapter. No hard authorization is returned.
"""
import torch
from torch import nn
import hashlib
from .rea_encoder import motion_state_features

class CausalWorldBridge(nn.Module):
    def __init__(self,factual,start_adapter):
        super().__init__();self.factual=factual;self.start=start_adapter
    def forward(self,inputs,candidate,*,scene_id,actor_ids,world_ids,context_step,cutoff=0.,relation=None,mode_indices=None,conditional_log_prior=None,source_digest=None):
        """context_step(request, previous_xy, previous_velocity) -> (metadata,values,known).
        h=0 is the first interval start. Context may encode only the current
        public or hypothesized state of the same candidate/world, never teacher
        futures. Candidate controls are explicit interventions. All other
        protocol evolution remains the provider's responsibility.
        """
        self.factual.require_prefix_consistent_mode_prior()
        hist=inputs['history'];B,A=hist.shape[:2];H=candidate.shape[1];base_K=self.factual.modes;K=len(world_ids)
        if B!=1 or candidate.shape!=(1,H,3) or not H or not scene_id or len(actor_ids)!=A or len(set(actor_ids))!=A or not K or len(set(world_ids))!=K:raise ValueError('scene/mode/actor roster')
        if mode_indices is None:
            if K!=base_K or conditional_log_prior is not None:raise ValueError('one world per original mode or explicit expansion required')
        else:
            if len(mode_indices)!=K or any(type(i) is not int or not 0<=i<base_K for i in mode_indices) or set(mode_indices)!=set(range(base_K)):raise ValueError('expanded mode roster')
            if conditional_log_prior is None or conditional_log_prior.shape!=(K,) or not torch.isfinite(conditional_log_prior).all():raise ValueError('conditional world prior')
            for i in range(base_K):
                if not torch.allclose(conditional_log_prior[[j for j,q in enumerate(mode_indices) if q==i]].logsumexp(0),conditional_log_prior.new_zeros(()),atol=2e-5,rtol=0):raise ValueError('conditional mass must normalize within each base mode')
        dt=inputs['dt'];mask=inputs['actor_mask']
        if dt.shape!=(1,H) or not torch.isfinite(dt).all() or (dt[:,0]<=0).any() or (dt[:,1:]<=dt[:,:-1]).any():raise ValueError('clock')
        if not torch.isfinite(candidate).all() or not mask[0,0] or not torch.allclose(candidate[...,2],dt,rtol=0,atol=1e-6):raise ValueError('candidate or ego/clock')
        z=self.factual.encode_scene(inputs)
        if relation is not None:
            adapter,source,available=relation;z,_=adapter(z,source,available,mask)
        base=self.factual.decode_candidate(inputs,z,candidate)
        if mode_indices is not None:
            ix=torch.tensor(mode_indices,device=base['xy'].device);base=dict(xy=base['xy'].index_select(1,ix),logits=base['logits'].log_softmax(-1).index_select(1,ix)+conditional_log_prior.to(base['logits'])[None])
        raw=motion_state_features(inputs);cur=hist[:,:,-1];heading=torch.stack((cur[...,3],cur[...,2]),-1);speed=cur[...,4:6].norm(dim=-1);vehicle=(inputs['category'][...,0]>.5)&mask;vehicle=vehicle.clone();vehicle[:,0]=False
        cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*dt[:,None,:,None];r=base['xy']-cv[:,None];mag=r.norm(dim=-1);avg=mag.cumsum(-1)/torch.arange(1,H+1,device=r.device,dtype=r.dtype);along=(r*heading[:,None,:,None]).sum(-1)
        rel=((candidate[:,None,:,:2]-cv)/30.)[:,None].expand(1,K,A,H,2);context=self.start.context(torch.cat((z,raw),-1))[:,None].expand(1,K,A,-1)
        prev=cur[:,None,:,:2].expand(1,K,A,2).clone();vel=cur[:,None,:,4:6].expand_as(prev).clone();survival=r.new_zeros((1,K,A));disp=survival.clone();dv=survival.clone();previous_cdf=survival.clone();knots=[];hazards=[];contexts=[]
        import math
        if not math.isfinite(cutoff):raise ValueError("cutoff")
        for h in range(H):
            # Only this candidate prefix is visible to the context provider.
            digest=hashlib.sha256(candidate[:,:h+1].detach().cpu().contiguous().numpy().tobytes()+dt[:,:h+1].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            request=dict(scene_id=scene_id,actor_ids=tuple(actor_ids),world_ids=tuple(world_ids),step=h,domain="DECLARED_HYPOTHESIS",candidate_digest=digest,cutoff=float(cutoff),interval_start_s=float(cutoff)+(float(dt[0,h-1]) if h else 0.))
            if source_digest is not None:
                if not isinstance(source_digest,str) or not source_digest:raise ValueError('source digest')
                request['source_digest']=source_digest
            if mode_indices is not None:request['base_mode_indices']=tuple(mode_indices)
            meta,x,known=context_step(dict(request),prev.clone(),vel.clone())
            if meta!=request:raise ValueError('context identity/step/domain')
            if x.shape!=(1,K,A,self.start.context_dim) or known.shape!=x.shape or known.dtype!=torch.bool or not torch.isfinite(x[known]).all():raise ValueError('context values')
            x=torch.where(known,x,torch.zeros_like(x));contexts.append(known.clone())
            th=dt[:,h,None,None].expand(1,K,A);feat=torch.cat((context,along[...,h,None],mag[...,h,None],avg[...,h,None],rel[...,h,:],th[...,None],x,known.to(r.dtype)),-1);o=self.start.step(feat);hazards.append(o[...,0]);survival=survival+torch.nn.functional.logsigmoid(-o[...,0]);cdf=-torch.expm1(survival)
            a=2*o[...,2].tanh()*(previous_cdf+cdf)/2;step=dt[:,h]-(dt[:,h-1] if h else 0);step=step[:,None,None];disp=disp+dv*step+.5*a*step.square();dv=dv+a*step;previous_cdf=cdf
            w=((1-speed).clamp(0,1)*vehicle)[:,None,:,None];xy=base['xy'][...,h,:]+w*((2*o[...,1].sigmoid()-1)[...,None]*r[...,h,:]+disp[...,None]*heading[:,None]);xy=xy.clone();xy[:,:,0]=candidate[:,None,h,:2]
            vel=(xy-prev)/step[...,None];prev=xy;knots.append(xy)
        from .public_temporal import hazard_log_probs
        lp=hazard_log_probs(torch.stack(hazards,-1));return dict(xy=torch.stack(knots,-2),logits=base['logits'],start_log_probs=lp,context_known=torch.stack(contexts,-2),formal_sc=False)
