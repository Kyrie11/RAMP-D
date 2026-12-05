"""Opt-in factual joint-mode feedback adapter, not a validated dynamics or REA kernel.
Only current generated state and explicit candidate prefix are consumed. Hard
first-hit probabilities are derived once from paths; smooth loss is auxiliary.
"""
import math
import hashlib
import torch
from torch import nn
from .trajectory_response_mass import trajectory_first_hit_mass


def response_allowed(inputs, target, valid, *, threshold=.5, max_speed=.3):
    """Same sampled first displacement target; low-speed non-ego vehicles only.
    Missing knots allow either outcome. Never infer from interpolated positions.
    """
    if not math.isfinite(threshold) or not math.isfinite(max_speed) or min(threshold,max_speed)<=0:raise ValueError('response threshold')
    cur=inputs['history'][:,:,-1]; H=valid.shape[-1]
    if valid.dtype!=torch.bool or target.shape!=(*valid.shape,2) or valid.shape[:2]!=cur.shape[:2]:raise ValueError('target roster')
    if not torch.isfinite(target[valid]).all():raise ValueError('nonfinite observed target')
    selected=inputs['actor_mask'] & (inputs['category'][...,0]>.5) & (cur[...,4:6].norm(dim=-1)<max_speed)
    selected=selected.clone();selected[:,0]=False
    hit=(torch.where(valid[...,None],target,cur[:,:,None,:2])-cur[:,:,None,:2]).norm(dim=-1)>=threshold
    known_hit=valid&hit; known_no=valid&~hit
    earlier=torch.cat((torch.zeros_like(known_hit[...,:1]),known_hit[...,:-1].int().cumsum(-1)>0),-1)
    allowed=torch.cat((~known_hit.any(-1,keepdim=True),~known_no&~earlier),-1)
    return allowed,selected


def smooth_first_hit(xy,anchor,weights,*,threshold=.5,temperature=.12,epsilon=1e-5):
    """Auxiliary distribution: one common random positive threshold per path.
    CDF of a truncated logistic threshold evaluated at running maximum distance.
    Epsilon explicitly mixes a uniform distribution for finite optimization loss.
    Not the hard event distribution or the Gaussian trajectory density.
    """
    if not all(math.isfinite(x) for x in (temperature,epsilon,threshold)) or not 0<temperature or not 0<=epsilon<1 or not 0<threshold:raise ValueError('smoothing')
    if xy.ndim!=5 or xy.shape[-1]!=2 or anchor.shape!=(xy.shape[0],xy.shape[2],2) or weights.shape!=xy.shape[:2] or not all(torch.isfinite(x).all() for x in (xy,anchor,weights)) or (weights<0).any() or not torch.allclose(weights.sum(-1),torch.ones_like(weights[:,0]),atol=1e-6,rtol=0):raise ValueError('smooth path roster')
    d=(xy-anchor[:,None,:,None,:]).norm(dim=-1).cummax(-1).values
    floor=torch.sigmoid(d.new_tensor(-threshold/temperature));cdf=((torch.sigmoid((d-threshold)/temperature)-floor)/(1-floor)).clamp(0,1)
    bins=torch.cat((1-cdf[...,-1:],cdf[...,:1],cdf[...,1:]-cdf[...,:-1]),-1)
    p=(bins*weights[:,:,None,None]).sum(1)
    return (1-epsilon)*p+epsilon/p.shape[-1]


def auxiliary_nll(p,allowed,selected):
    info=selected & ~allowed.all(-1)
    return -(p*allowed).sum(-1)[info].log().mean() if info.any() else None


def geometry_features(pos,vel,heading,dimensions,actor_mask,vehicle_mask,*,return_identity=False):
    """[B,K,A] current generated pair geometry, no lane or awareness truth.
    Oriented projection; overlap retained. Nearest leader and its own leader;
    crossing proximity based on constant-velocity closest approach (proxy).
    """
    rel=pos[:,:,None,:,:]-pos[:,:,:,None,:]; dv=vel[:,:,None,:,:]-vel[:,:,:,None,:]
    f=heading; n=torch.stack((-f[...,1],f[...,0]),-1)
    dot=(f[:,:,:,None,:]*f[:,:,None,:,:]).sum(-1); cross=(f[:,:,:,None,:]*n[:,:,None,:,:]).sum(-1).abs()
    along=(rel*f[:,:,:,None,:]).sum(-1); lat=(rel*n[:,:,:,None,:]).sum(-1)
    L,W=dimensions.unbind(-1); halfL=L[:,None,:,None]/2; halfW=W[:,None,:,None]/2
    otherL=L[:,None,None,:]/2;otherW=W[:,None,None,:]/2
    gap=along-halfL-dot.abs()*otherL-cross*otherW
    lateral_extent=halfW+cross*otherL+dot.abs()*otherW
    A=pos.shape[2];pair=actor_mask[:,None,:,None]&actor_mask[:,None,None,:]&~torch.eye(A,dtype=torch.bool,device=pos.device)[None,None]
    lead=pair & vehicle_mask[:,None,None,:] & (along>0)&(along<45)&(dot>.85)&(lat.abs()<lateral_extent+.4)
    g,idx=gap.masked_fill(~lead,1e4).min(-1); found=lead.any(-1)
    get=lambda v:v.gather(-1,idx)
    speed=vel.norm(dim=-1); close=-(dv*f[:,:,:,None,:]).sum(-1).gather(-1,idx[...,None]).squeeze(-1)
    lead2=get(found)&found; g2=get(g); v2=get(get(speed));
    # CPA is a geometric proxy; not a predicted safe gap or TTC certificate.
    tau=(-(rel*dv).sum(-1)/dv.square().sum(-1).clamp_min(1e-5)).clamp(0,3)
    dist=(rel+tau[...,None]*dv).norm(dim=-1); conflict=pair & (dot.abs()<.85) & (rel.norm(dim=-1)<35)
    c,ci=dist.masked_fill(~conflict,1e4).min(-1); cf=conflict.any(-1);ct=tau.gather(-1,ci[...,None]).squeeze(-1)
    zero=lambda x,m:torch.where(m,x,0.)
    features=torch.stack((speed/15,found.float(),zero(g.clamp(-10,40)/20,found),zero(close.clamp(-15,15)/10,found),zero(get(speed)/15,found),lead2.float(),zero(g2.clamp(-10,40)/20,lead2),zero(v2/15,lead2),cf.float(),zero(c.clamp(max=30)/15,cf),zero(ct/3,cf)),-1)
    return (features,torch.where(found,idx,-1),g) if return_identity else features


class JointResponseRollout(nn.Module):
    """Shared persistent base mode; recurrent per-agent correction to base increments.
    The base is a factual trajectory proposal, not a physical dynamics guarantee.
    Geometry is recomputed from the jointly generated previous knot, not truth.
    """
    def __init__(self,base,hidden=32):
        super().__init__();base.require_prefix_consistent_mode_prior();self.base=base
        d=base.mode.shape[-1];self.initial=nn.Linear(2*d,hidden);self.cell=nn.GRUCell(15,hidden);self.delta=nn.Linear(hidden,2);self.protocol=nn.Linear(12,15,bias=False)
        nn.init.zeros_(self.protocol.weight)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        for p in base.parameters():p.requires_grad_(False)
    def forward(self,inputs,candidate,*,dynamic=True,context_step=None,context_identity=None,feature_groups=None):
        if feature_groups is not None and not set(feature_groups)<= {'speed','gap','queue','conflict','age'}:raise ValueError('dynamic feature groups')
        z=self.base.encode_scene(inputs);out=self.base.decode_candidate(inputs,z,candidate)
        result=self._rollout(inputs,candidate,z,out['xy'],self.base.mode,dynamic=dynamic,context_step=context_step,context_identity=context_identity,feature_groups=feature_groups)
        return dict(result,logits=out['logits'])

    def refine_worlds(self,inputs,candidate,proposal,*,context_step=None,context_identity=None,feature_groups=None,encoded=None):
        """Refine already materialized finite latent atoms without changing weights.
        Factorized training likelihood applies only BEFORE this coupled mapping.
        Output has no logits: a sub-probability set must not be softmaxed.
        """
        if proposal.get('scope')!='FINITE_FACTORED_PROPOSAL_ONLY' or inputs['history'].shape[0]!=1 or not proposal['worlds']:raise ValueError('finite proposal contract')
        rows=proposal['worlds'];ids=[r['scene_mode'] for r in rows];mass=[r['probability'] for r in rows];keys=[(r['scene_mode'],tuple(r['local_modes'])) for r in rows]
        if not all(math.isfinite(proposal[x]) and 0<=proposal[x]<=1+2e-6 for x in ('represented_mass','residual')) or len(set(keys))!=len(keys) or any(type(k) is not int or not 0<=k<self.base.modes for k in ids) or any(not math.isfinite(p) or p<0 for p in mass) or abs(math.fsum(mass)-proposal['represented_mass'])>2e-6 or abs(math.fsum(mass)+proposal['residual']-1)>2e-6:raise ValueError('finite proposal mass')
        xy=torch.stack([r['xy'] for r in rows])[None];z=self.base.encode_scene(inputs) if encoded is None else encoded
        result=self._rollout(inputs,candidate,z,xy,self.base.mode[ids],dynamic=True,context_step=context_step,context_identity=context_identity,feature_groups=feature_groups)
        return dict(result,assignments=keys,probabilities=mass,represented_mass=proposal['represented_mass'],residual=proposal['residual'],scope='COUPLED_REFINEMENT_OF_FINITE_PROPOSAL_NOT_CALIBRATED_REA',real_world_residual=None)

    def _rollout(self,inputs,candidate,z,xy,mode_embeddings,*,dynamic,context_step,context_identity,feature_groups):
        if 'anchor_is_estimate' in inputs and inputs['anchor_is_estimate'].any():raise ValueError('estimated anchor not validated for feedback rollout')
        B,K,A,H,_=xy.shape
        if mode_embeddings.shape!=(K,self.base.mode.shape[-1]) or H!=candidate.shape[1] or A!=inputs['history'].shape[1] or not torch.isfinite(xy).all():raise ValueError('rollout roster')
        cur=inputs['history'][:,:,-1];dt=inputs['dt'];mask=inputs['actor_mask'];vehicles=inputs['category'][...,0]>.5
        if context_step is not None and (B!=1 or not isinstance(context_identity,dict) or set(context_identity)!= {'scene_id','actor_ids','world_ids','cutoff'} or len(context_identity['actor_ids'])!=A or len(set(context_identity['actor_ids']))!=A or len(context_identity['world_ids'])!=K or len(set(context_identity['world_ids']))!=K or not math.isfinite(context_identity['cutoff'])):raise ValueError('declared context identity')
        if (dt[:,0]<=0).any() or (dt[:,1:]<=dt[:,:-1]).any() or not torch.allclose(candidate[...,2],dt):raise ValueError('clock')
        prev=cur[:,None,:,:2].expand(B,K,A,2);vel=cur[:,None,:,4:6].expand_as(prev);heading=cur[:,None,:,[3,2]].expand_as(prev)
        state=self.initial(torch.cat((z[:,None].expand(B,K,A,-1),mode_embeddings[None,:,None].expand(B,K,A,-1)),-1)).reshape(B*K*A,-1)
        active=(mask&vehicles).clone();active[:,0]=False;knots=[];geo=[];context_known=[];ages=prev.new_zeros(B,K,A);last_gap=ages;last_id=torch.full_like(ages,-1,dtype=torch.long)
        for j in range(H):
            step=(dt[:,j]-(dt[:,j-1] if j else 0))[:,None,None,None]
            geom,leader_id,gap=geometry_features(prev,vel,heading,cur[...,6:8],mask,vehicles,return_identity=True)
            # Known sampled positive gap-change span, not safety clearance or awareness.
            opened=(leader_id>=0)&(leader_id==last_id)&(gap-last_gap>.02);elapsed=(dt[:,j-1]-(dt[:,j-2] if j>1 else 0))[:,None,None] if j else 0.;ages=torch.where(opened,ages+elapsed,0.);last_gap=gap;last_id=leader_id
            base_prev=xy[...,j-1,:] if j else cur[:,None,:,:2];inc=xy[...,j,:]-base_prev
            active_geom=geom if dynamic else torch.zeros_like(geom)
            if feature_groups is not None:
                mask_geom=torch.zeros_like(geom)
                for name,cols in [('speed',(0,)),('gap',(1,2,3,4)),('queue',(5,6,7)),('conflict',(8,9,10))]:
                    if name in feature_groups:mask_geom[...,list(cols)]=1.
                active_geom=active_geom*mask_geom
            active_age=ages/3 if dynamic and (feature_groups is None or 'age' in feature_groups) else torch.zeros_like(ages)
            f=torch.cat((active_geom,inc/step/15,(dt[:,j,None,None].expand(B,K,A)/3)[...,None],active_age[...,None]),-1)
            if context_step is not None:
                digest=hashlib.sha256(candidate[:,:j+1].detach().cpu().contiguous().numpy().tobytes()+dt[:,:j+1].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                req=dict(context_identity,step=j,domain='DECLARED_HYPOTHESIS',candidate_digest=digest,interval_start_s=context_identity['cutoff']+(float(dt[0,j-1]) if j else 0.))
                meta,values,known=context_step(dict(req),prev.clone(),vel.clone())
                if meta!=req or values.shape!=(B,K,A,6) or known.shape!=values.shape or known.dtype!=torch.bool or not torch.isfinite(values[known]).all():raise ValueError('context contract')
                # Optional projection initially exactly zero; only declared perceived
                # context proxies. It is not authorization and never changes weights.
                f=f+self.protocol(torch.cat((torch.where(known,values,0.),known.to(f.dtype)),-1));context_known.append(known)
            state=self.cell(f.reshape(B*K*A,-1),state);corr=2*torch.tanh(self.delta(state)).reshape(B,K,A,2)*active[:,None,:,None]
            # Correct velocity increment; not an actuator or certified acceleration.
            nxt=prev+inc+step*corr;nxt=torch.cat((candidate[:,None,j:j+1,:2].expand(B,K,1,2),nxt[:,:,1:]),2)
            nxt=torch.where(mask[:,None,:,None],nxt,prev);vel=(nxt-prev)/step;speed=vel.norm(dim=-1,keepdim=True);heading=torch.where(speed>.2,vel/speed.clamp_min(1e-6),heading);prev=nxt;knots.append(nxt);geo.append(geom)
        return dict(xy=torch.stack(knots,-2),geometry=torch.stack(geo,-2),context_known=torch.stack(context_known,-2) if context_known else None,formal_sc=False)


def response_outputs(pred,inputs):
    w=pred['logits'].softmax(-1);anchor=inputs['history'][:,:,-1,:2]
    # Normalized conditional on representative mean paths only, not full density
    # or physical support. The true unrepresented real-world mass is unknown.
    r=trajectory_first_hit_mass(pred['xy'],anchor,w,w.new_zeros(w.shape[0]));r.update(scope='CONDITIONAL_REPRESENTATIVE_PATH_ATOMS_NOT_FULL_TRAJECTORY_DENSITY',world_residual=None);return r
