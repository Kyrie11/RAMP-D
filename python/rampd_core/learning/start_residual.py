"""Frozen joint residual adapter; no independent actor mode selection."""
import torch
from torch import nn
from .rea_encoder import motion_state_features
from .relation_context import ActorMapRelationQuery,actor_map_relations
class StartResidualAdapter(nn.Module):
    def __init__(self,d,raw_dim,hidden=32,*,map_query=False):
        super().__init__()
        self.map_query=ActorMapRelationQuery(d) if map_query else None
        self.context=nn.Sequential(nn.Linear(d+raw_dim+(16 if map_query else 0),hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.start=nn.Linear(hidden,1)
        self.gate=nn.Sequential(nn.Linear(hidden+3,hidden),nn.SiLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,encoded,raw,speed,cv,pred,map_context=None):
        parts=[encoded,raw]
        if self.map_query is not None:
            if map_context is None:raise ValueError("missing map context")
            parts.append(self.map_query(encoded,*map_context)[0])
        z=self.context(torch.cat(parts,-1));start=self.start(z).squeeze(-1)
        residual=pred['xy']-cv[:,None];mag=residual.norm(dim=-1);k=mag.shape[1]
        # Prefix-causal: never use residuals from a later candidate knot to gate an earlier knot.
        H=mag.shape[-1];avg=mag.cumsum(-1)/torch.arange(1,H+1,device=mag.device,dtype=mag.dtype)
        feat=torch.cat((z[:,None,:,None].expand(-1,k,-1,H,-1),start[:,None,:,None,None].expand(-1,k,-1,H,-1),avg[...,None],mag[...,None]),-1)
        gate=2*self.gate(feat).sigmoid().squeeze(-1);scale=1+(1-speed).clamp(0,1)[:,None,:,None]*(gate-1)
        return dict(xy=pred['xy']+residual*(scale-1)[...,None],logits=pred['logits']),start

def public_features(model,b,*,map_query=False):
    model.require_prefix_consistent_mode_prior();x=b['inputs'];z=model.encode_scene(x);p=model.decode_candidate(x,z,b['candidate']);raw=motion_state_features(x);speed=x['history'][:,:,-1,4:6].norm(dim=-1)
    return z,raw,speed,b['cv'],p,actor_map_relations(x) if map_query else None

def fixed_shrink(speed,cv,pred,amount):
    if not 0<=amount<=1:raise ValueError('shrink amount')
    scale=1-amount*(1-speed).clamp(0,1)
    return dict(logits=pred['logits'],xy=cv[:,None]+(pred['xy']-cv[:,None])*scale[:,None,:,None,None])

class StartTimeResidualAdapter(nn.Module):
    """Mode-conditional displacement-threshold time distribution and integrated
    longitudinal correction. Not a physical onset label or an independent actor mode.
    Candidate prefix is an explicit query, never an unobserved actual ego future.
    """
    def __init__(self,d,raw_dim,hidden=32,*,interval_average=False):
        super().__init__();self.interval_average=interval_average;self.context=nn.Sequential(nn.Linear(d+raw_dim,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.step=nn.Sequential(nn.Linear(hidden+6,hidden),nn.SiLU(),nn.Linear(hidden,3))
        with torch.no_grad():self.step[-1].weight[1:].zero_();self.step[-1].bias[1:].zero_();self.step[-1].bias[0].fill_(-4.)
    def forward(self,encoded,raw,speed,cv,pred,heading,dt,candidate,vehicle):
        from .public_temporal import hazard_log_probs
        if dt.ndim!=2 or not torch.isfinite(dt).all() or (dt[:,0]<=0).any() or (dt[:,1:]<=dt[:,:-1]).any():raise ValueError('positive increasing candidate clock required')
        z=self.context(torch.cat((encoded,raw),-1));r=pred['xy']-cv[:,None];B,K,A,H,_=r.shape
        along=(r*heading[:,None,:,None]).sum(-1);mag=r.norm(dim=-1);avg=mag.cumsum(-1)/torch.arange(1,H+1,device=r.device,dtype=r.dtype)
        # Only candidate knot h and earlier residuals enter h. Candidate is a
        # proposed path surrogate, not the realized world selected by a teacher.
        rel=(candidate[:,None,:,:2]-cv)/30.;rel=rel[:,None].expand(B,K,A,H,2)
        t=dt[:,None,None].expand(B,K,A,H)
        feat=torch.cat((z[:,None,:,None].expand(B,K,A,H,-1),along[...,None],mag[...,None],avg[...,None],rel,t[...,None]),-1)
        o=self.step(feat);lp=hazard_log_probs(o[...,0]);cdf=-torch.expm1(torch.nn.functional.logsigmoid(-o[...,0]).cumsum(-1)) # survival product complement
        # integrate a bounded learned correction; not a complete dynamics model.
        prior=torch.cat((torch.zeros_like(cdf[...,:1]),cdf[...,:-1]),-1)
        a=2*o[...,2].tanh()*((prior+cdf)/2 if self.interval_average else cdf);step=torch.diff(dt,dim=-1,prepend=torch.zeros_like(dt[:,:1]))[:,None,None]
        dv=a*step;vprior=torch.cat((torch.zeros_like(dv[...,:1]),dv.cumsum(-1)[...,:-1]),-1)
        displacement=(vprior*step+.5*a*step.square()).cumsum(-1)
        w=(1-speed).clamp(0,1)*vehicle;delta=w[:,None,:,None,None]*((2*o[...,1].sigmoid()-1)[...,None]*r+displacement[...,None]*heading[:,None,:,None])
        xy=pred['xy']+delta
        # Shared scene prior; mode-conditional hazards yield actor marginals
        # only for supervision. No independently chosen actor trajectory.
        logp=(pred['logits'].log_softmax(-1)[:,:,None,None]+lp).logsumexp(1)
        return dict(xy=xy,logits=pred['logits']),logp


def start_time_target(cur,target,valid,eligible):
    """First observed 0.5m displacement, 0 = no crossing within complete horizon.
    This is not physical acceleration onset. Missing future invalidates the label.
    """
    if cur.shape!=(*valid.shape[:-1],2) or target.shape!=(*valid.shape,2) or eligible.shape!=valid.shape[:-1] or valid.dtype!=torch.bool or eligible.dtype!=torch.bool:raise ValueError('start time shape/mask')
    mask=valid.all(-1)&eligible;displacement=(torch.where(valid[...,None],target,cur[:,:,None])-cur[:,:,None]).norm(dim=-1);hit=displacement>=.5
    ix=hit.long().argmax(-1)+1;return torch.where(hit.any(-1),ix,0),mask

class ResourceConditionedStartAdapter(StartTimeResidualAdapter):
    """Optional world-conditioned response candidate; not enabled by default.
    Context at h must be the *hypothesized start-of-interval* rule, occupancy,
    awareness and queue context, generated under that same candidate prefix.
    It is never a realized future label. The caller owns that provenance binding.
    """
    def __init__(self,d,raw_dim,context_dim=6,hidden=32):
        super().__init__(d,raw_dim,hidden);self.context_dim=context_dim
        self.step=nn.Sequential(nn.Linear(hidden+6+2*context_dim,hidden),nn.SiLU(),nn.Linear(hidden,3))
        with torch.no_grad():self.step[-1].weight[1:].zero_();self.step[-1].bias[1:].zero_();self.step[-1].bias[0].fill_(-4.)
    def forward(self,encoded,raw,speed,cv,pred,heading,dt,candidate,vehicle,world_context,context_known):
        from .public_temporal import hazard_log_probs
        B,K,A,H,D=pred['xy'].shape;shape=(B,K,A,H,self.context_dim)
        if D!=2 or world_context.shape!=shape or context_known.shape!=shape or context_known.dtype!=torch.bool:raise ValueError('world context shape/mask')
        if not torch.isfinite(world_context[context_known]).all():raise ValueError('known world context nonfinite')
        if dt.shape!=(B,H) or not torch.isfinite(dt).all() or (dt[:,0]<=0).any() or (dt[:,1:]<=dt[:,:-1]).any():raise ValueError('clock')
        if candidate.shape!=(B,H,3) or heading.shape!=(B,A,2) or vehicle.shape!=(B,A) or vehicle.dtype!=torch.bool:raise ValueError('candidate or actor axes')
        z=self.context(torch.cat((encoded,raw),-1));r=pred['xy']-cv[:,None];along=(r*heading[:,None,:,None]).sum(-1);mag=r.norm(dim=-1);avg=mag.cumsum(-1)/torch.arange(1,H+1,device=r.device,dtype=r.dtype)
        rel=((candidate[:,None,:,:2]-cv)/30.)[:,None].expand(B,K,A,H,2);t=dt[:,None,None].expand(B,K,A,H)
        context=torch.where(context_known,world_context,torch.zeros_like(world_context))
        feat=torch.cat((z[:,None,:,None].expand(B,K,A,H,-1),along[...,None],mag[...,None],avg[...,None],rel,t[...,None],context,context_known.to(r.dtype)),-1)
        o=self.step(feat);lp=hazard_log_probs(o[...,0]);cdf=-torch.expm1(torch.nn.functional.logsigmoid(-o[...,0]).cumsum(-1));prior=torch.cat((torch.zeros_like(cdf[...,:1]),cdf[...,:-1]),-1)
        # Interval-average CDF proxy avoids assigning all endpoint event mass to
        # the beginning of the interval; this is still a learned correction.
        a=2*o[...,2].tanh()*(prior+cdf)/2;step=torch.diff(dt,dim=-1,prepend=torch.zeros_like(dt[:,:1]))[:,None,None];dv=a*step;vprior=torch.cat((torch.zeros_like(dv[...,:1]),dv.cumsum(-1)[...,:-1]),-1)
        displacement=(vprior*step+.5*a*step.square()).cumsum(-1)
        w=(1-speed).clamp(0,1)*vehicle;delta=w[:,None,:,None,None]*((2*o[...,1].sigmoid()-1)[...,None]*r+displacement[...,None]*heading[:,None,:,None])
        return dict(xy=pred['xy']+delta,logits=pred['logits']), (pred['logits'].log_softmax(-1)[:,:,None,None]+lp).logsumexp(1)


def start_time_support(cur,target,valid,eligible):
    """First sampled crossing or right-censored observed prefix. Zero = >H.
    No onset inference after a missing sample; no use of future validity as input.
    """
    if cur.shape!=(*valid.shape[:-1],2) or target.shape!=(*valid.shape,2) or eligible.shape!=valid.shape[:-1] or valid.dtype!=torch.bool or eligible.dtype!=torch.bool:raise ValueError('start support shape')
    if valid.shape[-1]<1 or not torch.isfinite(cur[eligible]).all() or not torch.isfinite(target[valid&eligible[...,None]]).all():raise ValueError('valid start evidence')
    prefix=valid.long().cumprod(-1).bool();safe=torch.where(prefix[...,None],target,cur[...,None,:]);hit=prefix&((safe-cur[...,None,:]).norm(dim=-1)>=.5)
    first=hit.long().argmax(-1)+1;H=valid.shape[-1];bins=torch.arange(H+1,device=valid.device)
    tail=(bins==0)|(bins>prefix.sum(-1)[...,None]);allowed=torch.where(hit.any(-1)[...,None],bins==first[...,None],tail)
    return allowed,eligible&prefix.any(-1)


def start_support_nll(logp,allowed,known):
    if logp.shape!=allowed.shape or allowed.dtype!=torch.bool or known.shape!=logp.shape[:-1] or known.dtype!=torch.bool or (known&~allowed.any(-1)).any():raise ValueError('start support likelihood')
    active=known&~allowed.all(-1)
    if not active.any():return None
    v=logp[active];a=allowed[active]
    if not torch.isfinite(v).all() or not torch.allclose(v.logsumexp(-1),torch.zeros_like(v[...,0]),atol=2e-5):raise ValueError('normalized start distribution required')
    return -v.masked_fill(~a,-torch.inf).logsumexp(-1).mean()
