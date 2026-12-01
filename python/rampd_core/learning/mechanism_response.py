"""Declared longitudinal free rollouts with persistent response hypotheses.
Ego query is prescribed progress. Other vehicles use generated states only.
"""
import torch
from torch import nn
class MechanismResidual(nn.Module):
    def __init__(self,kind='residual'):
        super().__init__();self.kind=kind
        if kind not in ('baseline','profiled','idm','calibrated','residual'):raise ValueError('response kind')
        self.net=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.cal=nn.Parameter(torch.zeros(2))
    def forward(self,b):
        s,v,L,valid=(b[k] for k in ('s','v','length','roster'));ego=b['ego'];clocks=b['clock'];event=b['event'];rec=b['receipt'];lag=b['lag'];obs=b['obs'];profile=b['profile'];dt=.1
        H=ego.shape[1]-1;hist=[];out=[];speeds=[];accs=[]
        for h in range(H):
            t=h*dt;diff=s[:,None,:]-s[:,:,None];candidates=(diff>0)&valid[:,None,:]&valid[:,:,None]
            d=torch.where(candidates,diff,torch.full_like(diff,1e6));_,idx=d.min(-1);has=candidates.any(-1)
            gap=torch.where(has,s.gather(1,idx)-s-(L+L.gather(1,idx))/2,60.);lead=torch.where(has,v.gather(1,idx),8.)
            local=b['physical_at'][:,h,None]&(s-L/2<=clocks[:,1,None])&(s+L/2+obs[:,3,None]>=clocks[:,0,None])&valid
            hist.append(local);mature=torch.zeros_like(local)
            for j in range(h+1):mature=torch.where((j<=b['mature_index'][:,h])[:,None],hist[j],mature)
            aware=b['received_at'][:,:,h]|mature
            stopgap=clocks[:,0,None]-s-L/2;stop=aware&(stopgap>=0)&(stopgap<gap);gap=torch.where(stop,stopgap,gap);lead=torch.where(stop,0.,lead)
            headway=torch.full_like(v,1.4)
            if self.kind!='baseline':headway=headway+profile[:,None]*.6
            if self.kind=='calibrated':headway=(headway+.8*torch.tanh(self.cal[0])).clamp(.6,3.)
            g=(gap-2).clamp_min(0);desired=torch.minimum(torch.minimum(lead+g/headway,torch.sqrt((lead.square()+6*g).clamp_min(1e-8))),torch.full_like(v,8.));a=(desired-v)*.8
            if self.kind=='idm':
                # Strong source-family mechanism baseline. Same declared headway,
                # but not allowed to read other actors' future velocities.
                desired_gap=2.+headway*v+(v*(v-lead)/(2*(1.5*4.)**.5)).clamp_min(0)
                interaction=has|stop
                idm=1.5*(1-(v/8).pow(4)-(desired_gap/gap.clamp_min(.05)).square())
                a=torch.where(interaction,torch.minimum((8-v)*.8,idm),(8-v)*.8)
            if self.kind=='calibrated':a=a*(1+.5*torch.tanh(self.cal[1]))
            if self.kind=='residual':
                f=torch.stack((v/8,lead/8,gap.clamp(-10,60)/20,stop.to(v.dtype),aware.to(v.dtype),profile[:,None].expand_as(v),(s-clocks[:,0,None]).clamp(-50,50)/20),-1);a=a+2*torch.tanh(self.net(f).squeeze(-1))
            a=a.clamp(-4,1.5);a=torch.where(valid,a,0.);d=torch.where(a<0,torch.minimum(torch.full_like(v,dt),v/(-a).clamp_min(1e-8)),dt);sn=s+v*d+.5*a*d.square();vn=(v+a*dt).clamp_min(0)
            sn=torch.cat((ego[:,h+1,None],sn[:,1:]),1);vn=torch.cat((((ego[:,h+1]-ego[:,h])/dt).clamp_min(0)[:,None],vn[:,1:]),1);s,v=sn,vn;out.append(s);speeds.append(v);accs.append(a)
        return torch.stack(out,-1),torch.stack(speeds,-1),torch.stack(accs,-1)
