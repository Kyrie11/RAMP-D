#!/usr/bin/env python3
"""Real logged motion probe, history-only leader selection, leader CV, no rule truth."""
import argparse,sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import load_cache
import torch,numpy as np
from torch import nn

def examples(row):
    h=np.asarray(row['inputs']['history']);cat=np.asarray(row['inputs']['category']);xy=np.asarray(row['targets']['xy']);valid=np.asarray(row['targets']['valid'],dtype=bool);cur=h[:,-1];out=[]
    if not np.allclose(row['inputs']['forecast_dt'],np.arange(1,31)*.1):raise ValueError('3s 10Hz required')
    for i,c in enumerate(cur):
        if row['actor_ids'][i]==row['ego_id'] or cat[i,0]!=1 or c[9]!=1:continue
        axis=c[[3,2]];normal=np.array([-axis[1],axis[0]]);v=float(c[4:6]@axis)
        if not .99<=np.linalg.norm(axis)<=1.01 or not 0<=v<=22 or c[6]<=0:continue
        rel=cur[:,:2]-c[:2];gap=rel@axis-(c[6]+cur[:,6])*.5;lv=cur[:,4:6]@axis
        ok=(cat[:,0]==1)&(cur[:,9]==1)&(cur[:,6]>0)&(cur[:,[3,2]]@axis>=math.cos(math.radians(25)))&(np.abs(rel@normal)<=1.75)&(gap>=.5)&(gap<=35)&(lv>=0)&(lv<=22);ok[i]=False
        if not ok.any() or not valid[i].any():continue
        j=int(np.argmin(np.where(ok,gap,np.inf)));past=h[i];last=np.where((past[:,9]==1)&(past[:,8]<=-.25))[0];a=0.;known=bool(len(last))
        if known:k=last[-1];a=float(np.clip((v-past[k,4:6]@axis)/(-past[k,8]),-4,2))
        m=valid[i];target=(xy[i]-c[:2])@axis;lat=(xy[i]-c[:2])@normal
        out.append(dict(scene=row['scenario_id'],source=row['source_digest'],actor=row['actor_ids'][i],leader=row['actor_ids'][j],x=[v,float(lv[j]),float(gap[j]),a,float(known)],speed=float(np.linalg.norm(c[4:6])),y=np.where(m,target,0).tolist(),m=m.tolist(),lat=np.where(m,lat,0).tolist()))
    return out
class Following(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.par=nn.Parameter(torch.zeros(3));self.net=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,H=30):
        v,lead,g0,a,known=x.unbind(-1);s=torch.zeros_like(v);out=[];dt=.1
        for h in range(H):
            gap=g0+lead*(h*dt)-s;headway=1.4;acc=1.5;desired=13.9
            if self.kind in ('calibrated','residual'):headway=1.4+.8*torch.tanh(self.par[0]);acc=1.5+.7*torch.tanh(self.par[1]);desired=13.9+7*torch.tanh(self.par[2])
            star=2+headway*v+(v*(v-lead)/(2*(acc*3.)**.5)).clamp_min(0);u=acc*(1-(v/desired).pow(4)-(star/gap.clamp_min(.05)).square())
            if self.kind=='cv':u=torch.zeros_like(v)
            if self.kind=='damped_ca':u=a*math.exp(-h*dt)*known
            if self.kind=='residual':u=u+2*torch.tanh(self.net(torch.stack((v/15,lead/15,gap.clamp(-10,50)/20,a/4,known,(v-lead)/15),-1)).squeeze(-1))
            u=u.clamp(-4,2);d=torch.where(u<0,torch.minimum(torch.full_like(v,dt),v/(-u).clamp_min(1e-8)),dt);s=s+v*d+.5*u*d.square();v=(v+dt*u).clamp_min(0);out.append(s)
        return torch.stack(out,-1)
def pack(rows):return tuple(torch.tensor([r[k] for r in rows],dtype=torch.bool if k=='m' else torch.float32) for k in ('x','y','m','lat','speed'))
def metrics(p,x,y,m,lat,speed):
    e=(p-y).abs();low=speed<.3;full=m.all(-1);start=(y.abs()>=.5)&m;pos=low&start.any(-1);neg=low&full&~start.any(-1);pp=(p.abs()>=.5).any(-1)
    def ade(group):
        k=m&group[:,None];return float(e[k].mean()) if k.any() else None
    return dict(knots=int(m.sum()),ADE=float(e[m].mean()),low_ADE=ade(low),start_ADE=ade(pos),hold_ADE=ade(neg),start_positive=int(pos.sum()),start_negative=int(neg.sum()),TP=int((pp&pos).sum()),TN=int((~pp&neg).sum()),lateral_abs_mean=float(lat[m].abs().mean()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
    sets,s=load_cache(a.cache);rows={k:[r for scene in v for r in examples(scene)] for k,v in sets.items()};assert not {r['scene'] for r in rows['training']}&{r['scene'] for r in rows['validation']};assert not {r['source'] for r in rows['training']}&{r['source'] for r in rows['validation']};data={k:pack(v) for k,v in rows.items()};del sets
    for k,v in rows.items():(a.output/f'{k}.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in v))
    res=[]
    for seed in (7,17,27):
        for kind in ('cv','damped_ca','idm','calibrated','residual'):
            torch.manual_seed(seed);model=Following(kind);x,y,m,_,_=data['training'];opt=torch.optim.Adam(model.parameters(),lr=.01)
            if kind in ('calibrated','residual'):
                for ep in range(a.epochs):
                    for ix in torch.randperm(len(x)).split(512):
                        opt.zero_grad();pred=model(x[ix]);loss=(pred-y[ix]).abs()[m[ix]].mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
                torch.save(model.state_dict(),a.output/f'{kind}_{seed}.pt')
            with torch.no_grad():x,y,m,l,speed=data['validation'];r=metrics(model(x),x,y,m,l,speed)
            res.append(dict(seed=seed,kind=kind,**r));print(res[-1],flush=True)
    summary=dict(scope='REAL_FACTUAL_HISTORY_SELECTED_LONGITUDINAL_PAIRS_LEADER_CV_NO_CAUSAL_OR_RESOURCE_LABEL',cache_hashes=s['files'],counts={k:dict(rows=len(v),scenes=len({r['scene'] for r in v})) for k,v in rows.items()},results=res,formal_sc=False,full_joint_training_allowed=False,validation_is_reused_dev=True,leader_future_input=False)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
