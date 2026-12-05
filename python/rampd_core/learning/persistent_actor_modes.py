"""Opt-in scene / actor latent proposal pilot, not a full REA transition.
One scene mode is shared. Conditional on it, each actor selects ONE persistent
local path for the whole horizon. Local paths currently interact with the base
scene proposal, not other actors' sampled latent choices. This factorization
is deliberately explicit; it must not be called a closed-loop joint physics
kernel. No mode is part of the verifier support definition.
"""
import math
import torch
from torch import nn
from .joint_response_rollout import geometry_features, smooth_first_hit


class PersistentActorModes(nn.Module):
    def __init__(self,base,*,local_modes=5,hidden=32,motion_basis="legacy_additive"):
        super().__init__();base.require_prefix_consistent_mode_prior()
        if local_modes not in (1,5,9):raise ValueError('pilot mode count')
        if motion_basis not in ('legacy_additive','delayed_replacement','mixed_progress_restart'):raise ValueError('motion basis')
        self.motion_basis=motion_basis
        self.base=base;self.local_modes=local_modes;d=base.mode.shape[-1]
        base.requires_grad_(False)
        self.context=nn.Sequential(nn.Linear(2*d+12,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.local_logits=nn.Linear(hidden,local_modes);self.local_delta=nn.Linear(hidden,local_modes)
        nn.init.zeros_(self.local_logits.weight);nn.init.zeros_(self.local_logits.bias);nn.init.zeros_(self.local_delta.weight);nn.init.zeros_(self.local_delta.bias)
        # Persistent candidate priors: base, hold, early/middle/late forward motion.
        delays=[0.] if local_modes==1 else [0.,0.,.2,.9,1.6] if local_modes==5 else [0.,0.,0.,.3,.6,.9,1.2,1.5,1.8]
        self.register_buffer('delay',torch.tensor(delays));self.register_buffer('forward_mask',torch.tensor([0.,0.]+[1.]*(local_modes-2))[:local_modes]);self.register_buffer('scale',torch.tensor([1.,0.]+[1.]*(local_modes-2))[:local_modes])
    def forward(self,inputs,candidate,*,feature_groups=('gap','queue','conflict','speed')):
        return self.decode_candidate(inputs,self.base.encode_scene(inputs),candidate,feature_groups=feature_groups)
    def decode_candidate(self,inputs,z,candidate,*,feature_groups=('gap','queue','conflict','speed')):
        if 'anchor_is_estimate' in inputs and inputs['anchor_is_estimate'].any():raise ValueError('estimated anchor not validated for persistent modes')
        if not set(feature_groups)<= {'gap','queue','conflict','speed'}:raise ValueError('feature groups')
        pred=self.base.decode_candidate(inputs,z,candidate);xy=pred['xy'];B,K,A,H,_=xy.shape;cur=inputs['history'][:,:,-1];dt=inputs['dt'];mask=inputs['actor_mask'];veh=inputs['category'][...,0]>.5
        pos=cur[:,None,:,:2].expand(B,K,A,2);v=cur[:,None,:,4:6].expand_as(pos);heading=cur[:,None,:,[3,2]].expand_as(pos)
        geom=geometry_features(pos,v,heading,cur[...,6:8],mask,veh);gm=torch.zeros_like(geom)
        for name,cols in [('speed',(0,)),('gap',(1,2,3,4)),('queue',(5,6,7)),('conflict',(8,9,10))]:
            if name in feature_groups:gm[...,list(cols)]=geom[...,list(cols)]
        # geometry_features returns 11 features; pad explicit reserved slot.
        gm=torch.cat((gm,torch.zeros_like(gm[...,:1])),-1)
        h=self.context(torch.cat((z[:,None].expand(B,K,A,-1),self.base.mode[None,:,None].expand(B,K,A,-1),gm),-1));local=self.local_logits(h)
        active=(mask&veh&(cur[...,4:6].norm(dim=-1)<.3)).clone();active[:,0]=False
        # Mode probabilities for inactive actors are not meaningful; collapse
        # identical paths to local atom zero, keeping exact normalized weights.
        lp=local.log_softmax(-1);inactive=torch.full_like(lp,-torch.inf);inactive[...,0]=0.;lp=torch.where(active[:,None,:,None],lp,inactive)
        origin=cur[:,None,:,None,None,:2];disp=xy[:,:,:,None]-origin
        t=dt[:,None,None,None,:];elapsed=(t-self.delay[None,None,None,:,None]).clamp_min(0)
        speed=(1.+.8*torch.tanh(self.local_delta(h)))[...,None];progress=.5*speed*elapsed.square().clamp(max=9.)*self.forward_mask[None,None,None,:,None]
        path=origin+disp*self.scale[None,None,None,:,None,None]+progress[...,None]*heading[:,:,:,None,None,:]
        if self.motion_basis in ('delayed_replacement','mixed_progress_restart'):
            # Preserve mode zero exactly. Other modes are alternative paths,
            # not added to an already moving baseline. Brake the observed
            # low-speed velocity before waiting, then accelerate along heading.
            # This is a sampled kinematic proposal, not a validated dynamics tube.
            s0=v.norm(dim=-1)[...,None,None];brake_t=torch.minimum(t,s0)
            braking=(s0*brake_t-.5*brake_t.square())[...,None]*(v/v.norm(dim=-1,keepdim=True).clamp_min(1e-6))[:,:,:,None,None,:]
            elapsed=(t-torch.maximum(self.delay[None,None,None,:,None],s0)).clamp_min(0)
            accel=speed;ta=torch.minimum(elapsed,4./accel)
            progress=(.5*accel*ta.square()+4.*(elapsed-ta))*self.forward_mask[None,None,None,:,None]
            alternative=origin+braking+progress[...,None]*heading[:,:,:,None,None,:]
            replacement=torch.cat((xy[:,:,:,None],alternative[:,:,:,1:]),3)
            if self.motion_basis=='delayed_replacement':path=replacement
            else:
                # Distinct alternatives, not a weighted average of coordinates.
                # Keep progress augmentation for early modes; use brake/restart
                # alternatives for hold and later modes. Existing weights need retraining.
                use_replacement=(torch.arange(self.local_modes,device=xy.device)==1)|(torch.arange(self.local_modes,device=xy.device)>=max(3,self.local_modes//2+1))
                path=torch.where(use_replacement[None,None,None,:,None,None],replacement,path)
        path=torch.where(active[:,None,:,None,None,None],path,xy[:,:,:,None].expand_as(path))
        path=torch.cat((candidate[:,None,None,None,:,:2].expand(B,K,1,self.local_modes,H,2),path[:,:,1:]),2)
        return dict(xy=path,scene_logits=pred['logits'],local_log_weights=lp,formal_sc=False,scope='FACTORED_PERSISTENT_PROPOSAL_NOT_INTERACTING_LATENT_ROLLOUT',motion_basis=self.motion_basis)


def factored_nll(pred,target,valid,*,sigma=1.,family='radial_laplace'):
    """log sum_K pi_K prod_A sum_L q_AL p(trajectory_AL).
    L is fixed across time. Missing knots excluded before arithmetic.
    """
    xy=pred['xy'];sl=pred['scene_logits'];lp=pred['local_log_weights']
    if family not in ('gaussian','radial_laplace') or not math.isfinite(sigma) or sigma<=0 or valid.dtype!=torch.bool or target.shape!=(*valid.shape,2) or xy.ndim!=6 or xy.shape[:1]+xy.shape[2:3]+xy.shape[4:]!=target.shape or lp.shape!=xy.shape[:4] or sl.shape!=xy.shape[:2]:raise ValueError('factored roster')
    if not valid.any():return None
    if not torch.isfinite(target[valid]).all() or not torch.isfinite(xy).all() or not torch.isfinite(sl).all() or torch.isnan(lp).any() or torch.isposinf(lp).any() or not torch.allclose(lp.logsumexp(-1),torch.zeros_like(lp[...,0]),atol=2e-6,rtol=0):raise ValueError('invalid density parameters')
    m=valid[:,None,:,None,:,None];diff=torch.where(m,xy,0.)-torch.where(valid[...,None],target,0.)[:,None,:,None]
    e=diff.square().sum(-1)/(2*sigma*sigma) if family=='gaussian' else diff.norm(dim=-1)/sigma
    logp=-(e+math.log(2*math.pi*sigma*sigma))*valid[:,None,:,None,:]
    actor=torch.logsumexp(lp+logp.sum(-1),-1);scene=torch.logsumexp(sl.log_softmax(-1)+actor.sum(-1),-1)
    return -scene.sum()/valid.sum()


def atom_mass(pred,anchor):
    xy=pred['xy'];weights=pred['scene_logits'].softmax(-1)[:,:,None,None]*pred['local_log_weights'].exp();hits=(xy-anchor[:,None,:,None,None,:]).norm(dim=-1)>=.5
    first=torch.where(hits.any(-1),hits.int().argmax(-1)+1,0);bins=torch.nn.functional.one_hot(first,xy.shape[-2]+1).to(xy.dtype)
    return (bins*weights[...,None]).sum((1,3))


def soft_mass(pred,anchor,*,temperature=.12,epsilon=1e-5):
    xy=pred['xy'];B,K,A,L,H,_=xy.shape
    # Each actor's local mixture is normalized independently, then the common
    # scene mode is mixed once. Never multiply an independent response score.
    paths=xy.permute(0,2,1,3,4,5).reshape(B*A,K*L,1,H,2)
    w=(pred['scene_logits'].softmax(-1)[:,:,None,None]*pred['local_log_weights'].exp()).permute(0,2,1,3).reshape(B*A,K*L)
    return smooth_first_hit(paths,anchor.reshape(B*A,1,2),w,temperature=temperature,epsilon=epsilon).reshape(B,A,H+1)


def representative_top(pred):
    """Joint MAP discrete latent assignment, not independently best ADE mode."""
    lp=pred['local_log_weights'];score=pred['scene_logits'].log_softmax(-1)+lp.max(-1).values.sum(-1);k=score.argmax(-1);b=torch.arange(len(k),device=k.device);l=lp[b,k].argmax(-1);a=torch.arange(l.shape[1],device=k.device);return pred['xy'][b[:,None],k[:,None],a[None],l]


@torch.no_grad()
def materialize_top_worlds(pred, *, batch_index=0, budget=16, required=()):
    """Bounded exact top atoms of the finite factored proposal (heap k-best).
    Each assignment is (scene mode, local mode for EVERY actor). Required
    assignments can be supplied by structural/SC-critical coverage; never
    renormalize the selected masses. Residual is for this finite proposal only,
    not the probability mass of all physically feasible real-world futures.
    """
    import heapq
    if type(budget) is not int or budget<1 or not 0<=batch_index<len(pred['xy']):raise ValueError('world budget/index')
    xy=pred['xy'][batch_index];prior=pred['scene_logits'][batch_index].double().log_softmax(-1);lp=pred['local_log_weights'][batch_index].double();K,A,L=lp.shape
    if xy.shape[:3]!=(K,A,L) or not torch.isfinite(prior).all() or torch.isnan(lp).any() or torch.isposinf(lp).any() or not torch.allclose(lp.logsumexp(-1),torch.zeros_like(lp[...,0]),atol=2e-6,rtol=0):raise ValueError('world mass roster')
    # Recompute normalization in double over the FULL local roster (not selected atoms).
    lp=lp-lp.logsumexp(-1,keepdim=True)
    # Stable local ranking for equal weights, drop only exact zero *proposal*
    # mass from top-probability heap. Explicitly required zero-weight atoms stay.
    ranks=[[sorted(range(L),key=lambda l:(-float(lp[k,a,l]),l)) for a in range(A)] for k in range(K)]
    seen=set();heap=[];chosen={}
    def score(k,local):return float(prior[k])+sum(float(lp[k,a,l]) for a,l in enumerate(local))
    def push(k,r):
        key=(k,r)
        if key in seen:return
        seen.add(key);local=tuple(ranks[k][a][v] for a,v in enumerate(r));s=score(k,local)
        if math.isfinite(s):heapq.heappush(heap,(-s,k,r,local))
    for k in range(K):push(k,(0,)*A)
    for k,l in required:
        l=tuple(l)
        if type(k) is not int or not 0<=k<K or len(l)!=A or any(type(x) is not int or not 0<=x<L for x in l):raise ValueError('required assignment')
        chosen[(k,l)]=score(k,l)
    if len(chosen)>budget:raise ValueError('required assignments exceed world budget')
    while heap and len(chosen)<budget:
        neg,k,r,l=heapq.heappop(heap);chosen.setdefault((k,l),-neg)
        for a in range(A):
            if r[a]+1<L:push(k,r[:a]+(r[a]+1,)+r[a+1:])
    rows=[]
    for (k,l),s in chosen.items():
        rows.append(dict(scene_mode=k,local_modes=l,probability=math.exp(s) if math.isfinite(s) else 0.,xy=xy[k,torch.arange(A,device=xy.device),list(l)]))
    total=math.fsum(r['probability'] for r in rows)
    if total>1+2e-6:raise ValueError('finite proposal mass > 1')
    # Small numerical round-off only. All represented atom weights unchanged.
    return dict(worlds=rows,represented_mass=total,residual=max(0.,1-total),scope='FINITE_FACTORED_PROPOSAL_ONLY',real_world_residual=None,formal_sc=False)
