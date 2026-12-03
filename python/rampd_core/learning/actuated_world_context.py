"""Declared actuated interlock context over generated common motion states.
Each world owns an independent copy of the existing controller. Signal ACK
and delivery are explicit simulated assumptions, never real sensor evidence.
Optional swept proxy is exact only for the declared fixed-heading linear
translation interpolation, NOT the continuous dynamics verifier's support.
"""
import math
import torch
from ..shared_resource_controller import SharedResourceController,sampled_polygon_occupancy

class ActuatedRegionContext:
    def __init__(self, *, scene_id,actor_ids,world_ids,cutoff,polygon,heading,dimensions,directions,delivery_ticks,linear_translation_proxy=False):
        from shapely.geometry import Polygon
        self.scene_id=scene_id;self.ids=tuple(actor_ids);self.world_ids=tuple(world_ids);self.cutoff=float(cutoff);self.poly=Polygon(polygon);self.heading=heading;self.dims=dimensions
        if not self.ids or len(set(self.ids))!=len(self.ids) or not self.world_ids or len(set(self.world_ids))!=len(self.world_ids) or set(directions)!=set(self.ids) or set(delivery_ticks)!=set(self.ids) or any(v is not None and (type(v) is not int or v<1) for v in delivery_ticks.values()) or not self.poly.is_valid or self.poly.area<=0 or not math.isfinite(self.cutoff):raise ValueError('declared actuated roster')
        if heading.shape!=(1,len(self.ids),2) or dimensions.shape!=(1,len(self.ids),2) or not torch.isfinite(heading).all() or not torch.isfinite(dimensions).all() or (dimensions<=0).any() or not torch.allclose(heading.norm(dim=-1),torch.ones_like(heading[...,0]),atol=1e-3,rtol=0):raise ValueError('footprint contract')
        self.directions=dict(directions);self.delays=dict(delivery_ticks);self.linear=linear_translation_proxy;self.controllers=[SharedResourceController(directions,clearance_ticks=2,green_ticks=6) for _ in self.world_ids];self.previous=[None]*len(self.world_ids);self.readbacks=[[] for _ in self.world_ids];self.audit=[]
    def __call__(self,req,p,v):
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        j=len(self.audit);A=len(self.ids);K=len(self.world_ids)
        if req['scene_id']!=self.scene_id or req['actor_ids']!=self.ids or req['world_ids']!=self.world_ids or req['cutoff']!=self.cutoff or req['step']!=j or abs(req['interval_start_s']-self.cutoff-j/10)>1e-5 or p.shape!=(1,K,A,2) or v.shape!=p.shape or not torch.isfinite(p).all() or not torch.isfinite(v).all():raise ValueError('actuated world identity/clock')
        out=p.new_zeros((1,K,A,6));known=torch.zeros_like(out,dtype=torch.bool);rows=[]
        for w,ctl in enumerate(self.controllers):
            boxes={}
            for i,aid in enumerate(self.ids):
                x,y=map(float,p[0,w,i]);c,s=map(float,self.heading[0,i]);L,W=map(float,self.dims[0,i]);boxes[aid]=[(x+c*a-s*b,y+s*a+c*b) for a,b in ((-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2))]
            occ=sampled_polygon_occupancy(list(self.poly.exterior.coords),boxes,self.ids)['occupancy']
            swept=None
            if self.linear and self.previous[w] is not None:
                swept=all(not unary_union([Polygon(boxes[a]),Polygon(self.previous[w][a])]).convex_hull.intersects(self.poly) for a in self.ids)
            # Explicit declared one-tick hardware readback. ACK at j refers to
            # the command that existed before controller step j, not its result.
            ack=ctl.command if j>0 else None
            if ack is not None:self.readbacks[w].append((j,ack))
            r=ctl.step(j,occ,prior_swept_empty=swept,ack=ack);self.previous[w]=boxes;messages={}
            for i,aid in enumerate(self.ids):
                d=self.delays[aid];eligible=[(tick,c) for tick,c in self.readbacks[w] if d is not None and tick+d<=j];msg=eligible[-1][1] if eligible else None
                messages[aid]=None if msg is None else dict(version=msg.version,direction=msg.direction)
                out[0,w,i,2]=float(occ[aid]);known[0,w,i,2]=True
                out[0,w,i,5]=float(msg is not None);known[0,w,i,5]=True
                if msg is not None:
                    stop=msg.direction!=self.directions[aid];out[0,w,i,0]=float(not stop);out[0,w,i,4]=float(stop);known[0,w,i,0]=known[0,w,i,4]=True
            rows.append(dict(world_id=self.world_ids[w],occupancy=occ,prior_swept_empty_proxy=swept,controller=r,public_messages=messages))
        self.audit.append(dict(step=j,worlds=rows,scope='DECLARED_ACTUATED_FIXED_HEADING_PROXY_NOT_NATIVE_CLEARANCE'))
        return req,out,known
