"""Typed public relation pilot. Not the complete REA or a safety verifier.
Per-agent query weights sources adaptively; unavailable sources are masked, not
interpreted as negative facts. Global events see only public protocol/context.
"""
import torch
from torch import nn

SOURCES=('motion','neighbor','resource','rule','information')
WIDTH=6

class RelationContext(nn.Module):
    def __init__(self, hidden=32, *, gated=True):
        super().__init__();self.gated=gated
        self.embed=nn.ModuleList(nn.Sequential(nn.Linear(WIDTH,hidden),nn.SiLU(),nn.Linear(hidden,hidden)) for _ in SOURCES)
        self.query=nn.Linear(hidden,hidden);self.keys=nn.Linear(hidden,hidden,bias=False)
        self.bias=nn.Parameter(torch.zeros(len(SOURCES)))
        self.out=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU())
    def forward(self,tokens,available):
        # [B,A,S,F], [B,A,S]. Motion contains self and must be present.
        if tokens.ndim!=4 or tokens.shape[-2:]!=(len(SOURCES),WIDTH) or available.shape!=tokens.shape[:-1] or available.dtype!=torch.bool or not available[...,0].all():raise ValueError('relation shape/self source')
        safe=torch.where(available[...,None],tokens,torch.zeros_like(tokens))
        if not torch.isfinite(safe).all():raise ValueError('nonfinite public relation')
        z=torch.stack([m(safe[:,:,i]) for i,m in enumerate(self.embed)],dim=2)
        q=self.query(z[:,:,0]);scores=(self.keys(z)*q[:,:,None]).sum(-1)/q.shape[-1]**.5+self.bias
        if not self.gated:scores=torch.zeros_like(scores)
        w=scores.masked_fill(~available,-torch.inf).softmax(-1)
        c=(w[...,None]*z).sum(2)
        return self.out(torch.cat((z[:,:,0],c),-1)),w

class RelationPilot(nn.Module):
    def __init__(self,horizon,head,variant='gated',hidden=32):
        super().__init__();self.head=head;self.horizon=horizon;self.variant=variant
        if variant not in ('flat','uniform','gated'):raise ValueError('variant')
        if variant=='flat':self.flat=nn.Sequential(nn.Linear(len(SOURCES)*(WIDTH+1),hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        else:self.relation=RelationContext(hidden,gated=variant=='gated')
        self.global_head=head in ('event','observation')
        self.readout=nn.Sequential(nn.Linear(hidden*2,hidden),nn.SiLU(),nn.Linear(hidden,horizon+1 if self.global_head else horizon if head=='occupancy' else 1))
    def encode(self,x,mask):
        if self.variant=='flat':
            z=self.flat(torch.cat((torch.where(mask[...,None],x,0.),mask[...,None].to(x.dtype)),dim=-1).flatten(-2));w=None
        else:z,w=self.relation(x,mask)
        return z,w
    def forward(self,x,mask):
        z,w=self.encode(x,mask);pooled=z.mean(1)
        if self.global_head:
            l=self.readout(torch.cat((z[:,0],pooled),-1));# existence and conditional time, normalized joint distribution
            return torch.cat((nn.functional.logsigmoid(-l[:,:1]),nn.functional.logsigmoid(l[:,:1])+l[:,1:].log_softmax(-1)),1),w
        l=self.readout(torch.cat((z,pooled[:,None].expand_as(z)),-1))
        return (l.transpose(1,2) if self.head=='occupancy' else l.squeeze(-1)),w


class PublicRelationAdapter(nn.Module):
    """Optional bridge for frozen factual Agent tokens. No data authorization.
    Upstream must provide public or explicitly hypothesized source embeddings,
    not actual hidden other-agent information. Missing evidence may be represented
    by an explicit public unknown token; availability mask is structural only.
    """
    TYPES=('agent','map','resource','rule','information','awareness_proxy')
    def __init__(self,d=64):
        super().__init__();self.d=d;self.query=nn.Linear(d,d);self.key=nn.ModuleList(nn.Linear(d,d) for _ in self.TYPES);self.value=nn.ModuleList(nn.Linear(d,d) for _ in self.TYPES);self.bias=nn.Parameter(torch.zeros(len(self.TYPES)));self.residual=nn.Linear(d,d,bias=False);nn.init.zeros_(self.residual.weight)
    def forward(self,agent,source,available,actor_mask):
        if agent.ndim!=3 or agent.shape[-1]!=self.d or source.shape!=(*agent.shape[:2],len(self.TYPES),self.d) or available.shape!=source.shape[:-1] or actor_mask.shape!=agent.shape[:2] or available.dtype!=torch.bool or actor_mask.dtype!=torch.bool:raise ValueError('typed adapter contract')
        mask=available&actor_mask[...,None];safe=torch.where(mask[...,None],source,0.)
        if not torch.isfinite(safe).all() or not torch.isfinite(agent).all():raise ValueError('nonfinite context')
        key=torch.stack([m(safe[:,:,j]) for j,m in enumerate(self.key)],2);value=torch.stack([m(safe[:,:,j]) for j,m in enumerate(self.value)],2);q=self.query(agent);score=(q[:,:,None]*key).sum(-1)/self.d**.5+self.bias
        # Null-source case: exact identity, no NaN from all masked softmax.
        w=score.masked_fill(~mask,-1e9).softmax(-1)*mask;w=w/w.sum(-1,keepdim=True).clamp_min(1e-8);delta=self.residual((w[...,None]*value).sum(2));return agent+delta,w


def actor_map_relations(inputs, *, per_kind=3):
    """Bounded static segment query from the existing factual cache, not lane membership.
    Uses closest point rather than segment midpoint; direction/degree/type preserved.
    Does not recover map segments already omitted by cache cropping.
    """
    if type(per_kind) is not int or not 1<=per_kind<=8:raise ValueError('map query budget')
    h=inputs['history'][:,:,-1];m=inputs['map'];av=inputs['actor_mask'];mv=inputs['map_mask']
    a,b=m[...,:2],m[...,2:4];v=b-a;length=v.norm(dim=-1);delta=h[:,:,None,:2]-a[:,None]
    frac=(delta*v[:,None]).sum(-1)/length[:,None].square().clamp_min(1e-8);frac=frac.clamp(0,1)
    rel=a[:,None]+frac[...,None]*v[:,None]-h[:,:,None,:2];dist=rel.norm(dim=-1);t=v/length[...,None].clamp_min(1e-8)
    f=torch.stack((h[...,3],h[...,2]),-1);left=torch.stack((-f[...,1],f[...,0]),-1)
    feat=torch.cat((torch.stack(((rel*f[:,:,None]).sum(-1)/30,(rel*left[:,:,None]).sum(-1)/30,(t[:,None]*f[:,:,None]).sum(-1),(t[:,None]*left[:,:,None]).sum(-1),frac,dist/30,length[:,None].expand_as(dist)/30),-1),m[:,None,:,6:].expand(-1,h.shape[1],-1,-1)), -1)
    values=[];masks=[];n=min(per_kind,m.shape[1]);
    for kind in (0,3,2,4,1): # lane, stop sign, road edge, crosswalk, road line
        mask=mv[:,None] & (m[:,None,:,8+kind]>.5) & av[...,None]
        d,ix=dist.masked_fill(~mask,torch.inf).topk(n,largest=False);values.append(feat.gather(2,ix[...,None].expand(-1,-1,-1,feat.shape[-1])));masks.append(torch.isfinite(d))
    out=torch.cat(values,2);valid=torch.cat(masks,2)
    return torch.where(valid[...,None],out,0.),valid

class ActorMapRelationQuery(nn.Module):
    """Learn within-map attention from actor state and relative segment geometry."""
    def __init__(self,d,hidden=16):
        super().__init__();self.q=nn.Linear(d,hidden);self.k=nn.Linear(17,hidden);self.v=nn.Linear(17,hidden)
    def forward(self,agent,features,valid):
        x=torch.where(valid[...,None],features,0.);q=self.q(agent);s=(self.k(x)*q[:,:,None]).sum(-1)/q.shape[-1]**.5-x[...,5]
        w=s.masked_fill(~valid,-1e9).softmax(-1)*valid;w=w/w.sum(-1,keepdim=True).clamp_min(1e-8)
        return (w[...,None]*self.v(x)).sum(-2),w


def bind_public_actor_sources(scene_id,cutoff,actor_ids,sources,*,d=64,offline=False):
    """Align typed actor source rows by ID, never by positional zip. Single scene.
    Each source carries explicit scene/cutoff/domain, IDs and validity. This is
    structural provenance checking, not proof that a caller's data are observed.
    Caller batches/pads the result using the factual actor mask.
    """
    from fractions import Fraction
    if not scene_id or not actor_ids or len(set(actor_ids))!=len(actor_ids) or type(d) is not int or d<1:raise ValueError('scene/actor identity')
    domains=('PUBLIC_OBSERVED','DECLARED_HYPOTHESIS')+ (('OFFLINE_CURRENT_LOG_PROXY',) if offline else ())
    if not set(sources)<=set(PublicRelationAdapter.TYPES):raise ValueError('unknown source type')
    sample=next(iter(sources.values()),None);device=sample['values'].device if sample is not None else 'cpu';dtype=sample['values'].dtype if sample is not None else torch.float32
    rows=[];masks=[];index={i:j for j,i in enumerate(actor_ids)}
    for name in PublicRelationAdapter.TYPES:
        out=torch.zeros(len(actor_ids),d,device=device,dtype=dtype);mask=torch.zeros(len(actor_ids),dtype=torch.bool,device=device)
        if name in sources:
            s=sources[name];ids=s['actor_ids'];v=s['values'];a=s['available']
            if s['scene_id']!=scene_id or Fraction(str(s['cutoff']))!=Fraction(str(cutoff)) or s['domain'] not in domains or len(set(ids))!=len(ids) or not set(ids)<=set(index) or v.shape!=(len(ids),d) or a.shape!=(len(ids),) or a.dtype!=torch.bool or v.device!=out.device or v.dtype!=out.dtype or a.device!=out.device:raise ValueError('source identity/cutoff/domain/shape')
            if not torch.isfinite(v[a]).all():raise ValueError('nonfinite available source')
            ii=torch.tensor([index[i] for i in ids],device=device,dtype=torch.long);out=out.index_copy(0,ii,torch.where(a[:,None],v,0.));mask=mask.index_copy(0,ii,a)
        rows.append(out);masks.append(mask)
    return torch.stack(rows,1),torch.stack(masks,1)
