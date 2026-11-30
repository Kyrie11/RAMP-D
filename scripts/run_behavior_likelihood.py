#!/usr/bin/env python3
"""Train noise likelihood on declared motion evidence; held-out family evaluation.
Known noise oracle and signal-only comparator; no real sensor calibration.
"""
import argparse,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.protocol_belief import declared_hypotheses
from rampd_core.datasets.shared_resource_scenario import ROSTER
from rampd_core.learning.behavior_likelihood import MotionNoiseLikelihood,SoftWorldBelief

def features(runs,T):
    f=[];signals=[];aw=[]
    for r in runs:
        frames=r['frames'];f.append([[[float(frames[k]['state'][i]-frames[max(k-1,0)]['state'][i]),float(frames[k-1]['state'][i] if k else frames[0]['state'][i])/45] for i in ROSTER] for k in range(T)])
        signals.append([frames[k]['public']['e']['signal'] for k in range(T)])
        aw.append([[float(frames[k]['public'][i]['signal']==ROSTER[i]) for i in ROSTER] for k in range(T)])
    return torch.tensor(f),signals,torch.tensor(aw)

def sigma(x):return .14+.24*x[...,0].abs()+.08*x[...,1].abs()

def run(out,seed=7,T=100,independent=False,replay=None):
    if type(T) is not int or not 2<=T<=160:raise ValueError("ticks")
    torch.manual_seed(seed);torch.set_num_threads(1);groups=[]
    for s in range(9):
      for wait in (0,12):
        runs=declared_hypotheses(s,ego_wait_ticks=wait,initial_support=(0,5) if independent else (0,2,5,8),release_support=tuple((e,*a) for e in (0,3) for a in ((0,0,0),(0,2,1))) if independent else ((0,0,0,0),(3,0,2,1)));x,signals,aw=features(runs,T);y=x[...,0]+sigma(x)*torch.randn_like(x[...,0]);groups.append((s,x,signals,aw,y))
    train=[g for g in groups if g[0]<6];test=[g for g in groups if g[0]>=6]
    x=torch.cat([g[1].flatten(0,2) for g in train]);y=torch.cat([g[4].flatten() for g in train]);m=MotionNoiseLikelihood();opt=torch.optim.AdamW(m.parameters(),lr=.008)
    if replay:
      m.load_state_dict(torch.load(replay,weights_only=True,map_location='cpu'))
    else:
      for _ in range(15):
        for ix in torch.randperm(len(x)).split(512):
          loss=-m(x[ix],y[ix]).mean();opt.zero_grad();loss.backward();opt.step()
    stats={n:dict(n=0,brier=0.,discordant=0,discordant_brier=0.,world_nll=0.,support_sum=0) for n in ('signal_only','constant_noise','learned','noise_oracle')}
    const=float((y-x[:,0]).square().mean().sqrt());nworld=0
    with torch.no_grad():
      for _,x,signals,aw,y in test:
        W=len(x);sc=sigma(x);res=y[:,None]-x[None,...,0]
        sig=torch.tensor([[0 if a is None else 1 if a=='A' else 2 for a in seq] for seq in signals]);support=(sig[:,None]==sig[None,:]).cumprod(-1).bool()
        assert support[torch.arange(W),torch.arange(W)].all()
        ls={'signal_only':torch.zeros_like(res[...,0]),'constant_noise':(-.5*(res/const).square()).sum(-1),'learned':m(x[None],y[:,None]).sum(-1),'noise_oracle':(-.5*(res/sc).square()-sc.log()).sum(-1)}
        for n,l in ls.items():
          logw=l.double().cumsum(-1).masked_fill(~support,-torch.inf);logw=logw-logw.logsumexp(1,keepdim=True);p=logw.exp();q=torch.einsum('wvt,vta->wta',p,aw.double())[...,1:];truth=aw[...,1:];err=(q-truth).square();proxy=torch.stack([sig== (1 if ROSTER[i]=='A' else 2) for i in list(ROSTER)[1:]],-1);d=proxy!=truth;v=stats[n];v['n']+=truth.numel();v['brier']+=float(err.sum());v['discordant']+=int(d.sum());v['discordant_brier']+=float(err[d].sum());v['world_nll']-=float(logw[torch.arange(W),torch.arange(W)].sum());v['support_sum']+=int(support.sum())
        nworld+=W*T
    for v in stats.values():
      v.update(mean_Brier=v['brier']/v['n'],discordant_Brier=v['discordant_brier']/v['discordant'] if v['discordant'] else None,world_NLL=v['world_nll']/nworld,mean_hard_support=v['support_sum']/nworld)
    out.mkdir(parents=True,exist_ok=False);torch.save(m.state_dict(),out/'likelihood.pt');report=dict(scope='DECLARED_SYNTHETIC_NOISY_MOTION_NOT_REAL_AWARENESS',seed=seed,ticks=T,train_families=6,test_families=3,runs=sum(len(g[1]) for g in groups),independent_release=independent,heldout_windows=nworld,constant_scale=const,results=stats,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7);p.add_argument('--ticks',type=int,default=100);p.add_argument('--independent-release',action='store_true');p.add_argument('--replay',type=Path);a=p.parse_args();run(a.output,a.seed,a.ticks,a.independent_release,a.replay)
