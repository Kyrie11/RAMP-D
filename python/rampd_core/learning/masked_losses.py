"""Joint mixture likelihood with one shared latent mode per scene.
Missing coordinates never contribute. Inactive heads are not instantiated/trained.
"""
import math
import torch


def joint_nll(pred,target,valid,sigma=1., *, family="gaussian"):
    """Scene-shared mixture. Radial Laplace is an optional proper robust density,
    with scale sigma in metres; Gaussian remains the paper pilot baseline."""
    if family not in ("gaussian", "radial_laplace"): raise ValueError("unknown likelihood family")
    if not math.isfinite(sigma) or sigma<=0: raise ValueError('positive fixed Gaussian sigma required')
    if valid.dtype!=torch.bool or target.ndim!=4 or target.shape[-1]!=2 or target.shape[:-1]!=valid.shape or pred['xy'].ndim!=5 or pred['xy'].shape[0]!=target.shape[0] or pred['xy'].shape[2:]!=target.shape[1:] or pred['logits'].shape!=pred['xy'].shape[:2] or not pred['xy'].shape[1]: raise ValueError('joint shape/mask')
    n=valid.sum((1,2)); eligible=n>0
    if not eligible.any(): return None
    # Select before arithmetic; invalid targets may be arbitrary, including NaN.
    y=torch.where(valid[...,None],target,0.); p=torch.where(valid[:,None,:,:,None],pred['xy'],0.)
    if not torch.isfinite(y).all() or not torch.isfinite(p).all() or not torch.isfinite(pred['logits'][eligible]).all(): raise ValueError('nonfinite active tensor')
    sq=(p-y[:,None]).square().sum(-1)
    energy = sq/(2*sigma*sigma) if family == 'gaussian' else (p-y[:,None]).norm(dim=-1)/sigma
    log_density=-(energy+math.log(2*math.pi*sigma*sigma))*valid[:,None]
    log_joint=log_density[eligible].sum((2,3))+pred['logits'][eligible].log_softmax(-1)
    return -torch.logsumexp(log_joint,dim=-1).sum()/n[eligible].sum()

@torch.no_grad()
def metric_sums(pred,target,valid,cv):
    n=valid.sum((1,2)); y=torch.where(valid[...,None],target,0.); xy=torch.where(valid[:,None,:,:,None],pred['xy'],0.)
    err=(xy-y[:,None]).norm(dim=-1)*valid[:,None]; sums=err.sum((2,3)); top=pred['logits'].argmax(-1); bi=torch.arange(len(top),device=top.device)
    # One best mode for entire scene, not per-agent oracle switching.
    cv_safe=torch.where(valid[...,None],cv,0.); cvsum=((cv_safe-y).norm(dim=-1)*valid).sum()
    # FDE at each actor's last valid future knot (not padded endpoint).
    H=valid.shape[-1]; idx=(valid*torch.arange(1,H+1,device=valid.device)).max(-1).values; actor_valid=idx>0
    top_err=err[bi,top]; end=top_err.gather(-1,(idx-1).clamp_min(0)[...,None]).squeeze(-1)*actor_valid
    return dict(knots=int(n.sum()),actors=int(actor_valid.sum()),scenes=int((n>0).sum()),top1_sum=float(sums[bi,top].sum()),joint_min_sum=float(sums.min(-1).values.sum()),cv_sum=float(cvsum),top1_fde_sum=float(end.sum()))


@torch.no_grad()
def mode_diagnostics(pred,target,valid,*,family='gaussian',sigma=1.,tie_m=1e-5):
    """Scene-shared rankings; responsibilities refer to the declared density only.
    Near-tied geometric modes do not constitute a correct/incorrect class label.
    """
    if family not in ('gaussian','radial_laplace') or sigma<=0:raise ValueError('mode density')
    mask=valid[:,None,:,:,None]; y=torch.where(valid[...,None],target,0.)
    xy=torch.where(mask,pred['xy'],0.); n=valid.sum((1,2)); out=[]
    for b in range(len(n)):
        if not n[b]: continue
        e=(xy[b]-y[b,None]).norm(dim=-1); sq=e.square().sum((1,2)); ade=e.sum((1,2))/n[b]
        energy=sq/(2*sigma*sigma) if family=='gaussian' else e.sum((1,2))/sigma
        prior=pred['logits'][b].softmax(-1); posterior=(pred['logits'][b].log_softmax(-1)-energy).softmax(-1)
        spread=[float((xy[b,i]-xy[b,j]).norm(dim=-1).sum()/n[b]) for i in range(len(prior)) for j in range(i)]
        top=int(prior.argmax()); ties=(ade<=ade.min()+tie_m).nonzero().flatten().tolist()
        ent=lambda q:float(-(q*q.clamp_min(1e-30).log()).sum())
        out.append(dict(prior=prior.tolist(),posterior=posterior.tolist(),top=top,oracle=int(sq.argmin()),pairwise_mean_m=sum(spread)/len(spread) if spread else 0.,valid_knots=int(n[b]),density_family=family,likelihood_oracle=int(energy.argmin()),geometric_oracle=int(ade.argmin()),geometric_ties=ties,geometric_top_in_ties=top in ties,geometric_rank_informative=len(ties)==1 and len(prior)>1,top1_oracle_ADE_gap_m=float(ade[top]-ade.min()),prior_entropy=ent(prior),posterior_entropy=ent(posterior),prior_posterior_brier_proxy=float((prior-posterior).square().sum())))
    return out


def weak_motion_targets(inputs,target,valid):
    """Offline observed-motion proxies, NOT parking/queue/intent labels.
    Only complete future windows; ego excluded by the factual validity mask.
    Two independent conditional binary tasks: low-speed start and moving deceleration.
    """
    if target.shape[:-1]!=valid.shape or valid.dtype!=torch.bool or target.shape[-1]!=2 or target.shape[-2]<6: raise ValueError('weak motion target shape')
    h=inputs['history'];cur=h[:,:,-1]; speed=cur[...,4:6].norm(dim=-1)
    full=valid.all(-1)&inputs['actor_mask']; full=full.clone();full[:,0]=False
    safe=torch.where(valid[...,None],target,cur[:,:,None,:2]); displacement=(safe-cur[:,:,None,:2]).norm(dim=-1).amax(-1)
    t=inputs['dt'];elapsed=t[:,-1]-t[:,-6]
    if (elapsed<=0).any():raise ValueError('weak motion query time')
    end_speed=(safe[:,:,-1]-safe[:,:,-6]).norm(dim=-1)/elapsed[:,None]
    y=torch.stack((displacement>=.5, end_speed<=speed-1.),-1)
    m=torch.stack((full&(speed<.3),full&(speed>=1.)), -1)
    return y,m


def weak_motion_bce(logits,target,valid):
    if logits.shape!=target.shape or target.shape!=valid.shape or valid.dtype!=torch.bool or target.dtype!=torch.bool:raise ValueError('weak motion mask')
    if not valid.any():return None
    return torch.nn.functional.binary_cross_entropy_with_logits(logits[valid],target[valid].float())


def scene_mode_quality_loss(logits, xy, target, valid, *, temperature_m=.2, tie_m=.01):
    """Auxiliary scene-level geometric score, NOT a likelihood or latent truth.
    Detached trajectories and targets; no loss for nearly indistinguishable modes.
    One shared scene mode and one scene weight, independent of knot count.
    """
    if not math.isfinite(temperature_m) or temperature_m<=0 or not math.isfinite(tie_m) or tie_m<0:raise ValueError('mode quality temperature/tie')
    if valid.dtype!=torch.bool or target.shape[:-1]!=valid.shape or xy.ndim!=5 or xy.shape[2:]!=target.shape[1:] or xy.shape[0]!=target.shape[0] or logits.shape!=xy.shape[:2]:raise ValueError('mode quality shapes')
    with torch.no_grad():
        n=valid.sum((1,2)); y=torch.where(valid[...,None],target,0.); p=torch.where(valid[:,None,:,:,None],xy.detach(),0.)
        ade=(p-y[:,None]).norm(dim=-1).sum((2,3))/n[:,None].clamp_min(1)
        active=(n>0)&(ade.amax(-1)-ade.amin(-1)>tie_m)
        if not active.any():return None
        q=(-ade[active]/temperature_m).softmax(-1)
    if not torch.isfinite(logits[active]).all() or not torch.isfinite(q).all():raise ValueError('nonfinite mode quality')
    return -(q*logits[active].log_softmax(-1)).sum(-1).mean()


def public_query_relevance(inputs,candidate,*,scale_m=8.):
    """A detached proximity proxy under CV and explicit ego query, not a true
    task-critical label or a complete resource support. Never uses targets.
    """
    if not math.isfinite(scale_m) or scale_m<=0:raise ValueError('relevance scale')
    with torch.no_grad():
        cur=inputs['history'][:,:,-1];dt=inputs['dt'];cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*dt[:,None,:,None]
        if candidate.shape!=(*dt.shape,3) or not torch.allclose(candidate[...,2],dt):raise ValueError('query clock')
        distance=(cv-candidate[:,None,:,:2]).norm(dim=-1).amin(-1)
        w=torch.exp(-distance/scale_m)*inputs['actor_mask'];w[:,0]=0
        return w


def weak_motion_event_aux(pred,inputs,candidate,target,valid,*,relevance_weight=0.):
    """Differentiable soft *mode-mean* event vote for factual weak targets.
    Not a full-density event likelihood or a causal response target. Masks
    exclude incomplete future windows. One shared scene mode distribution.
    """
    if not math.isfinite(relevance_weight) or relevance_weight<0:raise ValueError('relevance weight')
    labels,mask=weak_motion_targets(inputs,target,valid)
    xy=pred['xy'];cur=inputs['history'][:,:,-1];dt=inputs['dt']
    if xy.ndim!=5 or xy.shape[2:]!=target.shape[1:] or xy.shape[0]!=target.shape[0] or pred['logits'].shape!=xy.shape[:2]:raise ValueError('weak event shape')
    displacement=(xy-cur[:,None,:,None,:2]).norm(dim=-1).amax(-1)
    end_speed=(xy[:,:,:,-1]-xy[:,:,:,-6]).norm(dim=-1)/(dt[:,-1]-dt[:,-6])[:,None,None]
    speed=cur[...,4:6].norm(dim=-1)
    probs=torch.stack((torch.sigmoid((displacement-.5)/.15),torch.sigmoid((speed[:,None]-1.-end_speed)/.3)),-1)
    p=(probs*pred['logits'].softmax(-1)[:,:,None,None]).sum(1)
    if not torch.isfinite(p[mask]).all():raise ValueError('weak event nonfinite')
    w=1.+relevance_weight*public_query_relevance(inputs,candidate)
    terms=[]
    for j in range(2):
        m=mask[...,j]
        if m.any():
            loss=torch.nn.functional.binary_cross_entropy(p[...,j][m].clamp(1e-6,1-1e-6),labels[...,j][m].float(),reduction='none');terms.append((loss*w[m]).sum()/w[m].sum())
    return (torch.stack(terms).mean() if terms else None),[int(mask[...,j].sum()) for j in range(2)]
