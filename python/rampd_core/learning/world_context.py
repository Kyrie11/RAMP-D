"""Declared crosswalk-region closure hypotheses on current factual geometry.
This is a context interface probe, NOT a physical response simulator or labels.
World clocks are specified before inference. Geometry uses a frozen heading
proxy; exact polygon/continuous permission are separate verifier responsibilities.
"""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class ClosureHypothesis:
    world_id:str
    effective:float
    expires:float
    receipt_delay:float
    planned_on:float|None=None
    planned_off:float|None=None
    receipt_at:float|None=None
    delivery_enabled:bool=True
    actor_receipts:tuple|None=None  # actor ID -> relative receipt time; None entry = no delivery; absent = unknown
    def __post_init__(self):
        if not self.world_id or not all(math.isfinite(x) for x in (self.effective,self.expires,self.receipt_delay)) or not 0<=self.effective<self.expires or self.receipt_delay<0:raise ValueError('declared closure clock')
        a=self.effective if self.planned_on is None else self.planned_on;b=self.expires if self.planned_off is None else self.planned_off
        if not math.isfinite(a) or not math.isfinite(b) or not 0<=a<b:raise ValueError('announced closure clock')
        if type(self.delivery_enabled) is not bool or (self.receipt_at is not None and (not math.isfinite(self.receipt_at) or self.receipt_at<0)):raise ValueError('receipt clock')
        if self.actor_receipts is not None:
            if not isinstance(self.actor_receipts,tuple) or any(not isinstance(p,tuple) or len(p)!=2 or not isinstance(p[0],str) or not p[0] or p[1] is not None and (not isinstance(p[1],(int,float)) or isinstance(p[1],bool) or not math.isfinite(p[1]) or p[1]<0) for p in self.actor_receipts) or len(dict(self.actor_receipts))!=len(self.actor_receipts):raise ValueError('actor-specific receipt roster')
            if not self.delivery_enabled and any(t is not None for _,t in self.actor_receipts):raise ValueError('contradictory receipt assumptions')

class RegionContext:
    """Six-channel semantic contract. No observed future labels accepted.
    [no active perceived stop cue, forward gap/60, sampled overlap, leader speed/10,
     perceived restriction, receipt indicator]. A zero receipt indicator does not
     say an actor has no other possible awareness. No hard permission returned.
    Geometry is ego-local; heading is held as a proxy, not certified footprint.
    """
    def __init__(self,*,scene_id,actor_ids,cutoff,polygon,worlds,heading,actor_mask,dimensions):
        from shapely.geometry import Polygon
        self.scene_id=scene_id;self.ids=tuple(actor_ids);self.cutoff=float(cutoff);self.worlds=tuple(worlds);self.heading=heading;self.actor_mask=actor_mask;self.dimensions=dimensions
        self.poly=Polygon(polygon)
        if not self.poly.is_valid or self.poly.area<=0 or len(set(self.ids))!=len(self.ids) or len({w.world_id for w in worlds})!=len(worlds):raise ValueError('region identity')
        if any(w.actor_receipts is not None and not set(dict(w.actor_receipts))<=set(self.ids) for w in self.worlds):raise ValueError('receipt actor not represented')
        self.audit=[]
    def __call__(self,req,p,v):
        from shapely.geometry import Polygon
        if req['scene_id']!=self.scene_id or req['actor_ids']!=self.ids or req['world_ids']!=tuple(w.world_id for w in self.worlds) or req['cutoff']!=self.cutoff or req['step']!=len(self.audit):raise ValueError('context identity or order')
        from fractions import Fraction as Q
        t=Q(req['step'],10)
        if abs(req['interval_start_s']-self.cutoff-float(t))>1e-5:raise ValueError('region probe requires nominal 10 Hz grid')
        B,K,A,D=p.shape
        if B!=1 or K!=len(self.worlds) or A!=len(self.ids) or D!=2 or v.shape!=p.shape or not torch.isfinite(p).all() or not torch.isfinite(v).all():raise ValueError('world state')
        heading=self.heading;rel=p[:,:,None,:,:]-p[:,:,:,None,:];along=(rel*heading[:,None,:,None]).sum(-1);cross=(rel[...,0]*(-heading[:,None,:,None,1])+rel[...,1]*heading[:,None,:,None,0]);same=(heading[:,:,None,:]*heading[:,None,:,:]).sum(-1)>.7
        candidates=(along>0)&(cross.abs()<=2)&same[:,None]&self.actor_mask[:,None,None,:]&self.actor_mask[:,None,:,None]
        gap,ix=along.masked_fill(~candidates,torch.inf).min(-1);lead=v.gather(2,ix[...,None].expand(B,K,A,2));valid=torch.isfinite(gap)
        out=p.new_zeros((B,K,A,6));known=torch.zeros_like(out,dtype=torch.bool);out[...,1]=torch.where(valid,gap/60,0);out[...,3]=torch.where(valid,(lead*heading[:,None]).sum(-1)/10,0);known[...,1]=known[...,3]=valid
        # Discrete geometric proxy. Do not infer continuous clearance.
        records=[]
        for l,w in enumerate(self.worlds):
            on,off,delay=map(lambda x:Q(str(x)),(w.effective,w.expires,w.receipt_delay));actual=on<=t<off;pa=Q(str(w.effective if w.planned_on is None else w.planned_on));pb=Q(str(w.expires if w.planned_off is None else w.planned_off));receipt=w.delivery_enabled and t>=(Q(str(w.receipt_at)) if w.receipt_at is not None else pa+delay);perceived=pa<=t<pb and receipt
            per_actor={};receipt_map=None if w.actor_receipts is None else dict(w.actor_receipts)
            for i in range(A):
                if not bool(self.actor_mask[0,i]):continue
                x,y=map(float,p[0,l,i].detach());c,s=map(float,heading[0,i]);length,width=map(float,self.dimensions[0,i]);
                if length<=0 or width<=0:continue
                box=Polygon([(x+c*a-s*b,y+s*a+c*b) for a,b in ((-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2))]);contact=box.intersects(self.poly)
                out[0,l,i,2]=float(contact);known[0,l,i,2]=True
                # Region applicability is only a declared local approach proxy.
                ar=False if not w.delivery_enabled else receipt if receipt_map is None else (None if self.ids[i] not in receipt_map else receipt_map[self.ids[i]] is not None and t>=Q(str(receipt_map[self.ids[i]])))
                ap=None if ar is None else pa<=t<pb and ar
                per_actor[self.ids[i]]=dict(receipt=ar,message_only_restriction=ap)
                if box.distance(self.poly)<=25 and ar is not None:
                    out[0,l,i,0]=float(not ap);out[0,l,i,4]=float(ap);out[0,l,i,5]=float(ar);known[0,l,i,0]=known[0,l,i,4]=known[0,l,i,5]=True
            records.append(dict(world_id=w.world_id,actual_restriction=actual,receipt=receipt if receipt_map is None else None,perceived=perceived if receipt_map is None else None,actor_message_context=per_actor))
        self.audit.append(dict(step=req['step'],time=str(t),worlds=records,known=int(known.sum())))
        return req,out,known

class FrozenPrefixLinear(torch.nn.Module):
    """Separate parameters rather than zeroing gradients of a shared matrix:
    AdamW must not decay old columns when only new context is trained."""
    def __init__(self,linear,prefix_dim):
        super().__init__()
        if not isinstance(linear,torch.nn.Linear) or not 0<prefix_dim<linear.in_features:raise ValueError('linear prefix')
        self.prefix_dim=prefix_dim
        self.base=torch.nn.Linear(prefix_dim,linear.out_features,bias=linear.bias is not None).to(linear.weight)
        self.extra=torch.nn.Linear(linear.in_features-prefix_dim,linear.out_features,bias=False).to(linear.weight)
        with torch.no_grad():
            self.base.weight.copy_(linear.weight[:,:prefix_dim]);self.extra.weight.copy_(linear.weight[:,prefix_dim:])
            if linear.bias is not None:self.base.bias.copy_(linear.bias)
        self.base.requires_grad_(False)
    def forward(self,x):return self.base(x[...,:self.prefix_dim])+self.extra(x[...,self.prefix_dim:])

def context_only_training(adapter):
    """Opt-in initial training stage; use independent scope-approved labels only."""
    adapter.requires_grad_(False)
    if isinstance(adapter.step[0],FrozenPrefixLinear):adapter.step[0].extra.requires_grad_(True);return adapter
    layer=adapter.step[0];adapter.step[0]=FrozenPrefixLinear(layer,layer.in_features-2*adapter.context_dim)
    return adapter
