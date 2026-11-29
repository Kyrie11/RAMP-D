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
        return dict(xy=cv[:,None]+residual*scale[...,None],logits=pred['logits']),start

def public_features(model,b,*,map_query=False):
    x=b['inputs'];z=model.encode_scene(x);p=model.decode_candidate(x,z,b['candidate']);raw=motion_state_features(x);speed=x['history'][:,:,-1,4:6].norm(dim=-1)
    return z,raw,speed,b['cv'],p,actor_map_relations(x) if map_query else None

def fixed_shrink(speed,cv,pred,amount):
    if not 0<=amount<=1:raise ValueError('shrink amount')
    scale=1-amount*(1-speed).clamp(0,1)
    return dict(logits=pred['logits'],xy=cv[:,None]+(pred['xy']-cv[:,None])*scale[:,None,:,None,None])
