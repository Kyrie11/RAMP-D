"""Model-conditional projected-road context. Not perception, permission or SC.
Only current predicted positions and persistent hypothesized receipt/clock values
are read. Source/cache alignment and simulation targets are handled offline.
"""
from fractions import Fraction as Q
import torch

class ProjectedWorldContext:
    def __init__(self, *, scene_id, actor_ids, world_ids, cutoff, line, offsets, lengths, modeled, spec, event, enabled=True):
        self.scene_id=scene_id;self.actor_ids=tuple(actor_ids);self.world_ids=tuple(world_ids);self.cutoff=float(cutoff)
        self.line=line;self.offsets=offsets;self.lengths=lengths;self.modeled=modeled;self.spec=spec;self.event=event;self.enabled=enabled
        d=line[1:]-line[:-1];l=d.norm(dim=-1);good=l>1e-6
        self.orig=line[:-1][good];self.unit=d[good]/l[good,None];self.len=l[good];self.arc=torch.cat((l.new_zeros(1),l.cumsum(0)))[:-1][good]
        self.step=0;self.local_history=[];self.trace=[]
    def project(self,p):
        x=p-self.offsets[None,None];rel=x[...,None,:]-self.orig
        a=(rel*self.unit).sum(-1).clamp_min(0).minimum(self.len);dist=(rel-a[...,None]*self.unit).square().sum(-1);ix=dist.argmin(-1)
        return (self.arc+a).gather(-1,ix[...,None]).squeeze(-1),self.unit[ix]
    def __call__(self,req,p,v):
        if req['scene_id']!=self.scene_id or req['actor_ids']!=self.actor_ids or req['world_ids']!=self.world_ids or req['cutoff']!=self.cutoff or req['step']!=self.step or req.get('source_digest')!=self.spec['source_digest']:raise ValueError('projected context identity')
        t=Q(self.step,10);self.step+=1
        if abs(req['interval_start_s']-self.cutoff-float(t))>1e-5:raise ValueError('projected context clock')
        shape=(*p.shape[:-1],6);out=p.new_zeros(shape);known=torch.zeros(shape,dtype=torch.bool,device=p.device)
        if not self.enabled:return req,out,known
        # Discrete association and protocol are deterministic side computations;
        # no teacher state or gradient through argmin / boolean contact.
        with torch.no_grad():
            s,u=self.project(p);speed=(v*u).sum(-1);l=self.lengths;mask=self.modeled[None,None].expand_as(s);c=self.spec['closure'];lag=Q(self.spec.get('reaction_delay_s','0'))
            rel=s[:,:,None,:]-s[:,:,:,None];gap=rel-(l[:,None]+l[None,:])/2;candidate=(rel>0)&mask[:,:,None,:]&mask[:,:,:,None]
            g,ix=gap.masked_fill(~candidate,torch.inf).min(-1);valid=torch.isfinite(g);lv=speed.gather(-1,ix)
            out[...,1]=torch.where(valid,g.clamp(-10,60)/60,0);out[...,3]=torch.where(valid,lv/10,0);known[...,1]=known[...,3]=valid
            contact=(s+l/2>=c['start'])&(s-l/2<=c['end']);out[...,2]=contact;known[...,2]=mask
            obs=self.spec.get('observation_model');local=torch.zeros_like(mask)
            if obs and self.event and Q(obs['physical_on'])<=t<Q(obs['physical_off']):local=(s-l/2<=c['end'])&(s+l/2+obs['range_m']>=c['start'])&mask
            self.local_history.append(local)
            mature=next((self.local_history[i] for i in range(len(self.local_history)-1,-1,-1) if Q(i,10)<=t-lag),torch.zeros_like(mask))
            for i,aid in enumerate(self.actor_ids):
                if not self.modeled[i]:continue
                rec=self.spec['receipts'][aid];received=self.event and rec is not None and Q(rec)<=t
                # Act on the announced window, not hidden effectivity. A
                # received message can imply anticipatory braking before onset.
                belief=self.event and rec is not None and Q(rec)+lag<=t<Q(c['planned_off'])
                restriction=(mature[...,i]|belief)&(s[...,i]+l[i]/2<=c['start'])
                out[...,i,4]=restriction;out[...,i,0]=~restriction;out[...,i,5]=received
                known[...,i,4]=known[...,i,0]=known[...,i,5]=True
            self.trace.append(dict(step=req['step'],known=int(known.sum()),restricted=int(out[...,4].sum())))
        return req,out,known
