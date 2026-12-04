#!/usr/bin/env python3
"""Compare independent position knots and forward progress in a declared
straight non-reversing SUMO domain. This is not a general motion constraint."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from torch.nn import functional as F
from rampd_core.learning.supervision_objectives import joint_term,occupancy_term,causal_response_term
from rampd_core.learning.gradient_contract import audited_step
from probe_typed_supervision_losses import load,tensor


def run(source,out,steps):
    rows=load(source);torch.set_num_threads(1)
    def batch(sp):
        rr=[r for r in rows if r['route']=='joint_occupancy' and r['split']==sp];cc=[r for r in rows if r['route']=='causal_pair' and r['split']==sp]
        def feat(r):
            i=r['inputs'];return [v/10 for knot in i['history'][::5] for actor in knot for v in actor]+list(i['candidate_command'])+[i['dt']]
        X=tensor([feat(r) for r in rr]);Y=tensor([r['targets']['xy'] for r in rr]);m=tensor([r['targets']['xy_known'] for r in rr],torch.bool);occ=tensor([r['targets']['sampled_occupancy'] for r in rr],torch.bool);om=tensor([r['targets']['occupancy_known'] for r in rr],torch.bool);anchor=tensor([r['inputs']['history'][-1] for r in rr]);A=tensor([r['targets']['anchor_occupied'] for r in rr],torch.bool);dt=tensor([r['inputs']['dt'] for r in rr]);lo=tensor([r['inputs']['relative_resource'][0]-r['inputs']['vehicle_length_m']/2 for r in rr])[:,None,None];hi=tensor([r['inputs']['relative_resource'][1]+r['inputs']['vehicle_length_m']/2 for r in rr])[:,None,None];look={r['source']:j for j,r in enumerate(rr)};ia=[look[r['source']+':A'] for r in cc];ib=[look[r['source']+':B'] for r in cc];cm=tensor([r['targets']['known'] for r in cc],torch.bool)
        if not torch.allclose(Y[ib,1:]-Y[ia,1:],tensor([r['targets']['delta'] for r in cc]),atol=1e-5,rtol=0):raise ValueError('pair identity')
        p=torch.cat([anchor[...,0,None],Y[...,0]],-1);negative=int(((p[...,1:]-p[...,:-1])<-1e-5).sum())
        if not m.all() or negative or (anchor[...,1]<0).any():raise ValueError('forward-progress fixture not supported')
        return X,Y,m,occ,om,anchor,A,dt,lo,hi,ia,ib,cm
    tr=batch('training');va=batch('validation');H=tr[1].shape[-2];outrows=[]
    for seed in (7,17,27):
        for mode in ('direct','forward_progress'):
            torch.manual_seed(seed);net=nn.Sequential(nn.Linear(tr[0].shape[-1],32),nn.SiLU(),nn.Linear(32,3*H));opt=torch.optim.AdamW(net.parameters(),lr=.003)
            def pred(d):
                X,Y,m,occ,om,a,A,dt,*_=d;z=net(X).reshape(-1,3,H)
                if mode=='direct':p=z*10
                else:
                    # Integrate a learned nonnegative progress increment. Initial
                    # base is observed speed, not future true velocities.
                    step=(a[...,1]*dt[:,None]).clamp(min=.03,max=2.0);bias=torch.log(torch.expm1(step));p=a[...,0,None]+F.softplus(z+bias[...,None]).cumsum(-1)
                return p,torch.stack([p,torch.zeros_like(p)],-1)
            def terms(d):
                X,Y,m,occ,om,a,A,dt,lo,hi,ia,ib,cm=d;p,xy=pred(d);z=torch.minimum(p-lo,hi-p)
                return dict(joint=joint_term({'xy':xy[:,None],'logits':p.new_zeros((len(p),1))},Y,m,m,sigma=1.),occupancy=occupancy_term(z,occ,om,om),causal=causal_response_term(xy[ia,1:],xy[ib,1:],Y[ia,1:],Y[ib,1:],cm,cm))
            @torch.no_grad()
            def metrics(d):
                X,Y,m,occ,om,a,A,dt,lo,hi,ia,ib,cm=d;p,xy=pred(d);hard=(p>=lo)&(p<=hi);g=torch.cat([A[...,None],occ],-1);h=torch.cat([A[...,None],hard],-1);complete=om.all(-1);r={}
                for kind,truth,guess in [('enter',~g[...,:-1]&g[...,1:],~h[...,:-1]&h[...,1:]),('exit',g[...,:-1]&~g[...,1:],h[...,:-1]&~h[...,1:])]:
                    z=truth.any(-1)&complete;y=guess.any(-1)&complete;both=z&y;indices=torch.arange(1,H+1);ti=torch.where(truth,indices,H+1).amin(-1);pi=torch.where(guess,indices,H+1).amin(-1)
                    r[kind]=dict(trajectories_with_true_transition=int(z.sum()),trajectories_with_predicted_transition=int(y.sum()),TP=int(both.sum()),FP=int((y&~z).sum()),FN=int((z&~y).sum()),true_transition_count=int(truth[complete].sum()),predicted_transition_count=int(guess[complete].sum()),first_transition_time_MAE_s=float(((pi-ti).abs()*dt[:,None])[both].mean()) if both.any() else None)
                p0=torch.cat([a[...,0,None],p],-1);return dict(ADE_m=float((xy-Y).norm(dim=-1)[m].mean()),occupancy_errors=int(((hard!=occ)&om).sum()),backward_progress_steps=int(((p0[...,1:]-p0[...,:-1])<-1e-5).sum()),duration_MAE_s=float(((hard.sum(-1)-occ.sum(-1)).abs()*dt[:,None])[complete].mean()),events=r)
            before=metrics(va);logs=[]
            for _ in range(steps):logs.append(audited_step(net,opt,terms(tr),shared=list(net.parameters()),clip=5.))
            outrows.append(dict(seed=seed,mode=mode,before=before,after=metrics(va),max_preclip=max(x['pre_clip_norm'] for x in logs),clipped=sum(x['clipped'] for x in logs)))
    result=dict(scope='STRAIGHT_NONREVERSING_SUMO_DIAGNOSTIC_NOT_REAL_TRAJECTORY_MODEL',training_seed_families=2,validation_seed_families=1,steps=steps,results=outrows,formal_sc=False,training_allowed=False,online_allowed=False);out.write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=25);a=p.parse_args();run(a.source,a.output,a.steps)
