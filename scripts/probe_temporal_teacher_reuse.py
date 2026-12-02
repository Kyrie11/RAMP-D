#!/usr/bin/env python3
"""Exact restricted safe-wait tasks: one policy table gives viability, forced
wait deadline, temporal slack and search feedback. Not physical margin / SC."""
import argparse,json,sys,random,statistics
from pathlib import Path
from fractions import Fraction as Q
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from run_task_policy_pilot import make_game,features
from rampd_core.task_commitment_game import CommitmentGame,Task
import torch
from torch import nn


def evidence(g):
    full=g.solve();cells=[]
    for k,t in enumerate(g.grid):
        groups=g.groups(g.root,t);ok=all(g.actions(C,k) for C in groups)
        # Independently replay a policy that waits until t before choosing.
        if ok:
            root={str(g.observation(C[0],0)):g.policy(C,0) for C in g.groups(g.root,Q(0))} if t==0 else {str(g.observation(C[0],0)):dict(time='0',action='WAIT',until=str(t),branches={str(g.observation(D[0],t)):g.policy(D,k) for D in g.groups(C,t)}) for C in g.groups(g.root,Q(0))}
            assert all(g.replay(i,root[str(g.observation(i,0))])['accepted'] for i in g.root)
        cells.append(dict(t=str(t),viable=ok,groups=[list(C) for C in groups]))
    assert full['viable']==cells[0]['viable']
    assert not any(not a['viable'] and b['viable'] for a,b in zip(cells,cells[1:]))
    d=max((Q(c['t']) for c in cells if c['viable']),default=None)
    # Earliest achievable robust arrival in the exact integer deadline family.
    # All generated timings are integer. Not a continuous physical margin.
    earliest=None
    if full['viable']:
        for t in range(1,int(g.task.deadline)+1):
            alt=CommitmentGame(g.worlds,Task(g.task.goal,t,g.task.allowed_routes));
            if alt.solve()['viable']:earliest=t;break
        assert earliest is not None
    return dict(viability=full['viable'],forced_wait_deadline=None if d is None else float(d),temporal_slack=None if earliest is None else float(g.task.deadline-earliest),cells=cells,scope='DECLARED_SAFE_WAIT_FIXED_ROUTE_CLASS',physical_margin=None,formal_sc=False)


class Net(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.enc=nn.ModuleList([nn.Sequential(nn.Linear(19,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU()) for _ in range(3 if kind=='independent' else 1)]);self.head=nn.ModuleList([nn.Linear(48,1) for _ in range(3)])
    def forward(self,x):
        out=[]
        for j,h in enumerate(self.head):
            z=self.enc[j if self.kind=='independent' else 0](x);out.append(h(torch.cat((z.mean(1),z.amin(1)),-1)).squeeze(-1))
        return torch.stack(out,-1)


def run(out,epochs):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);games=[make_game(i+34000) for i in range(240)];rows=[evidence(g) for g in games];X=torch.tensor([features(g) for g in games]).float();Y=torch.tensor([[float(r['viability']),(r['temporal_slack'] or 0)/12,(r['forced_wait_deadline'] or 0)/12] for r in rows]);mask=Y[:,0].bool();results=[]
    from sklearn.metrics import average_precision_score
    for seed in (7,17,27):
        for kind in ('shared','independent'):
            torch.manual_seed(seed);m=Net(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(seed)
            for ep in range(epochs):
                for ix in torch.randperm(180,generator=rng).split(24):
                    p=m(X[ix]);loss=nn.functional.binary_cross_entropy_with_logits(p[:,0],Y[ix,0]);active=mask[ix];
                    if active.any():loss=loss+((p[active,1:]-Y[ix][active,1:])**2).mean()
                    opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():p=m(X[180:]);y=Y[180:];a=mask[180:];err=(p[a,1:]-y[a,1:])*12;results.append(dict(kind=kind,seed=seed,AP=float(average_precision_score(y[:,0],p[:,0].sigmoid())),Brier=float((p[:,0].sigmoid()-y[:,0]).square().mean()),slack_MAE=float(err[:,0].abs().mean()),deadline_MAE=float(err[:,1].abs().mean()),deadline_overestimate=int((err[:,1]>0).sum()),parameters=sum(p.numel() for p in m.parameters())))
    (out/'teacher.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));summary=dict(scope='DECLARED_SAFE_WAIT_NOT_CONTINUOUS_MARGIN_OR_GENERAL_DEFERRAL',train=180,validation=60,train_positive=int(mask[:180].sum()),validation_positive=int(mask[180:].sum()),results=results,formal_sc=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=15);a=p.parse_args();run(a.output,a.epochs)
