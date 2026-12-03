#!/usr/bin/env python3
"""SC-critical candidate-specific feasibility OR cost-counterexample learning.
All examples are declared finite games; labels come from independent replay.
Scores order checks only. Identical initial proposal and full support.
"""
import argparse,json,statistics,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.finite_receding_planner import optimize_cell,replay_from
from run_task_policy_pilot import make_game,features

def xfeat(g,p,selected,lower,B,k):
    a=p['action'];t=g.grid[k];pf=[float(a==v) for v in (*g.task.allowed_routes,'WAIT')]+[float(t)/12,float(lower)/12,len(selected)/len(B)]
    return torch.tensor([r+pf+[float(i in selected)] for i,r in enumerate(features(g))],dtype=torch.float32)
def structural(g,p,B,k):
    a=p['action'];t=g.grid[k]
    if a=='WAIT':return {i:sum(g.route(i,t,n) is None for n in g.task.allowed_routes)/3 for i in B}
    return {i:float(g.route(i,t,a) is None) for i in B}
def run(a):
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False);X=[];Y=[];feas_fail=cost_fail=0
    for seed in range(72000,72120):
        g=make_game(seed)
        for B in g.groups(g.root,Q(0)):
            r=optimize_cell(g,B,0,proposals=B[:1])
            for c in r['trace']:
                p=c['policy'];low=Q(c['lower']);sel=c['selected'];x=xfeat(g,p,sel,low,B,0)
                for i in B:
                    if i in sel:continue
                    arrival=replay_from(g,i,p,0);bad=arrival is None or arrival>low;feas_fail+=arrival is None;cost_fail+=arrival is not None and arrival>low;X.append(x[i]);Y.append(float(bad))
    X=torch.stack(X);Y=torch.tensor(Y);games=[make_game(s) for s in range(73000,73060)];results=[]
    def evaluate(kind,model=None):
        counts=[];objective=[];calls=[];episodes=[]
        for g in games:
            def priority(p,sel,lower,B,k):
                if kind=='fixed':return {}
                s=structural(g,p,B,k)
                if kind=='structural':return s
                with torch.no_grad():v=model(xfeat(g,p,sel,lower,B,k)).flatten().sigmoid().tolist()
                return {i:(v[i] if kind=='learned' else 2*s[i]+v[i]) for i in B}
            for B in g.groups(g.root,Q(0)):
                ref=optimize_cell(g,B,0,proposals=B);r=optimize_cell(g,B,0,proposals=B[:1],priority=priority);assert (ref['status'],ref['objective'])==(r['status'],r['objective']);counts.append(r['replays']);calls.append(len(r['trace']));objective.append(r['objective']);episodes.append(r['status'])
        return dict(kind=kind,agreement=len(counts),mean_replays=statistics.mean(counts),mean_candidate_checks=statistics.mean(calls),viable=sum(s=='OPTIMAL_FINITE_CLASS' for s in episodes))
    results.extend(evaluate(k) for k in ('fixed','structural'))
    for seed in (7,17,27):
        torch.manual_seed(seed);m=nn.Sequential(nn.Linear(X.shape[1],32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1));opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(a.epochs):
            for ix in torch.randperm(len(X)).split(64):
                loss=nn.functional.binary_cross_entropy_with_logits(m(X[ix]).flatten(),Y[ix]);opt.zero_grad();loss.backward();opt.step()
        for k in ('learned','hybrid'):results.append(dict(seed=seed,**evaluate(k,m)))
    d=dict(scope='FINITE_OBJECTIVE_COUNTEREXAMPLE_SEARCH_NOT_NATIVE_OR_REAL_LEARNING',training_families=120,validation_families=60,labels=len(Y),positive_feasibility_failures=feas_fail,positive_cost_violations=cost_fail,results=results,formal_sc=False,training_allowed=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(d,indent=2));print(d)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=15);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
