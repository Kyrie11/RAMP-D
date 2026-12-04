"""Scoped multi-objective gradient audit; no production authorization.
Protect-primary projects only auxiliaries on explicitly shared parameters.
It is a first-order gradient heuristic, not a guarantee after AdamW updates.
"""
import math
import torch

def audited_step(net,optimizer,terms,*,shared,routing='sum',clip=5.):
    if routing not in ('sum','protect_primary') or not math.isfinite(clip) or clip<=0:raise ValueError('routing')
    params=[p for p in net.parameters() if p.requires_grad];shared=list(shared);ids={id(p) for p in params}
    if len({id(p) for p in shared})!=len(shared) or any(id(p) not in ids for p in shared):raise ValueError('shared parameter roster')
    opt_params=[p for g in optimizer.param_groups for p in g['params']]
    opt_ids=[id(p) for p in opt_params]
    if len(set(opt_ids))!=len(opt_ids) or set(opt_ids)!=ids:raise ValueError('optimizer must own exactly trainable network parameters')
    active=[(k,t.value) for k,t in terms.items() if t.value is not None];optimizer.zero_grad(set_to_none=True)
    if not active:return dict(pre_clip_norm=0.,clipped=False,shared_norms={},cosines={},active=[],primary=None,routing=routing,skipped_no_supervision=True)
    if any(v.ndim or not torch.isfinite(v) or not v.requires_grad or terms[k].denominator<=0 for k,v in active):raise ValueError('invalid active loss')
    vec={};norm={}
    for k,l in active:
        g=torch.autograd.grad(l,shared,retain_graph=True,allow_unused=True) if shared else []
        z=torch.cat([(torch.zeros_like(p) if v is None else v).detach().flatten() for p,v in zip(shared,g)]) if shared else l.new_zeros(0)
        if not torch.isfinite(z).all():raise ValueError('nonfinite individual gradient')
        vec[k]=z;norm[k]=float(z.norm())
    cos={};names=list(vec)
    for i,k in enumerate(names):
        for j in names[i+1:]:cos[k+'|'+j]=float(torch.dot(vec[k],vec[j])/(vec[k].norm()*vec[j].norm())) if norm[k]>0 and norm[j]>0 else None
    sum(l for k,l in active).backward()
    if routing=='protect_primary' and len(active)>1 and shared:
        ref=vec[names[0]];den=ref.dot(ref);z=ref.clone()
        for k in names[1:]:
            q=vec[k];dot=q.dot(ref);z+=q-dot/den*ref if den>0 and dot<0 else q
        pos=0
        for p in shared:
            if p.grad is not None:p.grad=z[pos:pos+p.numel()].view_as(p).clone()
            pos+=p.numel()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):raise ValueError('nonfinite total gradient')
    g=float(torch.nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True))
    if g>0:optimizer.step()
    return dict(pre_clip_norm=g,clipped=g>clip,shared_norms=norm,cosines=cos,active=list(names),primary=names[0],routing=routing)
