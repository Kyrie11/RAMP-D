#!/usr/bin/env python3
"""History-only queue and static map context; not perceived signal or causal labels."""
import argparse,json,sys,math
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from probe_factual_following import examples,metrics,pack
from rampd_core.datasets.factual_dataset import load_cache
import numpy as np
import torch
from torch import nn

def context_examples(row):
    hist=np.asarray(row['inputs']['history']);ids=row['actor_ids'];maps=np.asarray(row['inputs']['map']).reshape(-1,16);out=examples(row)
    for r in out:
        i,j=ids.index(r['actor']),ids.index(r['leader']);a,b=hist[i],hist[j];axis=a[-1,[3,2]];normal=np.array([-axis[1],axis[0]])
        good=(a[:,9]==1)&(b[:,9]==1)&(a[:,8]<=-.25)&(np.abs(a[:,8]-b[:,8])<1e-6)&(np.abs((b[:,:2]-a[:,:2])@normal)<=1.75)&((b[:,:2]-a[:,:2])@axis>0)
        idx=np.flatnonzero(good);la=dg=0.;known=float(bool(len(idx)))
        if known:
            k=idx[-1];dt=-a[k,8];la=float(np.clip((b[-1,4:6]-b[k,4:6])@axis/dt,-4,2));old=float((b[k,:2]-a[k,:2])@axis-(b[k,6]+a[k,6])*.5);dg=float(np.clip((r['x'][2]-old)/dt,-20,20))
        def stopped(q):
            t=0.
            for v in q[::-1]:
                if v[9]!=1 or np.linalg.norm(v[4:6])>=.3:break
                t=-v[8]
            return float(t)
        geom=[]
        for kind in (3,4):
            dist=[]
            for seg in maps[maps[:,8+kind]==1]:
                aa=seg[:2]-a[-1,:2];bb=seg[2:4]-a[-1,:2];d=bb-aa;t=float(np.clip(-aa@d/max(d@d,1e-12),0,1));p=aa+t*d
                if -2<=p@axis<=35 and abs(p@normal)<=5:dist.append(max(0.,float(p@axis)))
            geom.extend([min(dist)/35 if dist else 0.,float(bool(dist))])
        r['ctx']=[la/4,dg/20,known,stopped(a),stopped(b),*geom]
    return out

class Response(nn.Module):
    def __init__(self,use_context,aux=False):
        super().__init__();self.use_context=use_context;self.aux=aux; # start head deliberately independent of motion weights
        self.par=nn.Parameter(torch.zeros(3));self.net=nn.Sequential(nn.Linear(15,16),nn.SiLU(),nn.Linear(16,1));self.start=nn.Sequential(nn.Linear(14,16),nn.SiLU(),nn.Linear(16,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,c,H=30):
        c=c if self.use_context else torch.zeros_like(c);v,lead,g0,a,known=x.unbind(-1);s=torch.zeros_like(v);out=[];dt=.1
        headway=1.4+.8*torch.tanh(self.par[0]);acc=1.5+.7*torch.tanh(self.par[1]);desired=13.9+7*torch.tanh(self.par[2]);logit=self.start(torch.cat((x/torch.tensor([15,15,20,4,1],device=x.device),c),-1)).squeeze(-1)
        for h in range(H):
            gap=g0+lead*(h*dt)-s;star=2+headway*v+(v*(v-lead)/(2*(acc*3.)**.5)).clamp_min(0);u=acc*(1-(v/desired).pow(4)-(star/gap.clamp_min(.05)).square());z=torch.cat((torch.stack((v/15,lead/15,gap.clamp(-10,50)/20,a/4,known,(v-lead)/15),-1),c),-1)
            u=(u+2*torch.tanh(self.net(z).squeeze(-1))).clamp(-4,2);d=torch.where(u<0,torch.minimum(torch.full_like(v,dt),v/(-u).clamp_min(1e-8)),dt);s=s+v*d+.5*u*d.square();v=(v+dt*u).clamp_min(0);out.append(s)
        return torch.stack(out,-1),logit

def average_precision(y,p):
    y=np.asarray(y,dtype=bool);p=np.asarray(p)
    if not len(y) or not y.any():return None
    order=np.argsort(-p,kind='stable');y=y[order];p=p[order];idx=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1];tp=np.cumsum(y)[idx];return float(np.sum(np.diff(np.r_[0,tp])*tp/(idx+1))/tp[-1])

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False);sets,meta=load_cache(a.cache);rows={k:[r for sc in v for r in context_examples(sc)] for k,v in sets.items()};del sets
    assert not {r['scene'] for r in rows['training']}&{r['scene'] for r in rows['validation']};assert not {r['source'] for r in rows['training']}&{r['source'] for r in rows['validation']}
    data={k:(*pack(v),torch.tensor([r['ctx'] for r in v],dtype=torch.float32)) for k,v in rows.items()};results=[]
    for seed in (7,17,27):
        for name,ctx,aux in [('zero',False,False),('history_map',True,False),('history_map_aux',True,True)]:
            torch.manual_seed(seed);model=Response(ctx,aux);opt=torch.optim.Adam(model.parameters(),lr=.01);x,y,m,lat,sp,c=data['training'];pos=((y.abs()>=.5)&m).any(-1);known=(sp<.3)&(pos|m.all(-1))
            for _ in range(a.epochs):
                for ix in torch.randperm(len(x)).split(512):
                    pred,logit=model(x[ix],c[ix]);loss=(pred-y[ix]).abs()[m[ix]].mean();kk=known[ix]
                    if aux and kk.any():loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(logit[kk],pos[ix][kk].float())
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                xv,yv,mv,lv,sv,cv=data['validation'];pred,l=model(xv,cv);res=metrics(pred,xv,yv,mv,lv,sv);p=((yv.abs()>=.5)&mv).any(-1);k=(sv<.3)&(p|mv.all(-1));res['trajectory_start_AP']=average_precision(p[k],pred[k].abs().amax(-1));res['aux_start_AP']=average_precision(p[k],l[k]) if aux else None
            torch.save(model.state_dict(),a.output/f'{name}_{seed}.pt');results.append(dict(seed=seed,kind=name,**res));print(results[-1],flush=True)
    counts={k:dict(rows=len(v),scenes=len({r['scene'] for r in v}),history_known=sum(r['ctx'][2]>0 for r in v),stop_candidates=sum(r['ctx'][6]>0 for r in v),crosswalk_candidates=sum(r['ctx'][8]>0 for r in v)) for k,v in rows.items()};report=dict(scope='FACTUAL_LONGITUDINAL_HISTORY_STATIC_GEOMETRY_PROBE_NOT_SIGNAL_PERMISSION_OR_AWARENESS',cache_hashes=meta['files'],counts=counts,results=results,validation_is_reused_dev=True,aux_head_shares_motion_parameters=False,formal_sc=False,full_joint_training_allowed=False);(a.output/'summary.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
