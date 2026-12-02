#!/usr/bin/env python3
"""Candidate-conditioned replay feedback: label only evaluated public policies.
Exact finite safe-wait game, not continuous or Native. Learned rank never prunes.
"""
import argparse,json,sys,random,statistics
from pathlib import Path
from fractions import Fraction as Q
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from torch import nn
from run_task_policy_pilot import make_game,features


def task_features(g,selected,policy):
    # Root public policy and selected hypotheses are known to the planner.
    # A world receives no realized future trace, replay verdict, or true hidden ID.
    root=policy[str(g.observation(g.root[0],Q(0)))];act=root['action'];acts=(*g.task.allowed_routes,'WAIT')
    def size(p):return 1+sum(size(q) for q in p.get('branches',{}).values() if q is not None)
    pf=[float(act==a) for a in acts]+[float(Q(root.get('until','0')))/12,min(size(root),20)/20]
    return torch.tensor([x+[float(i in selected)]+pf for i,x in enumerate(features(g))],dtype=torch.float32)


def structural(g,selected,policy):
    root=policy[str(g.observation(g.root[0],Q(0)))];a=root['action'];t=Q(0)
    # Known immediate resource constraint (not a solve or replay result).
    return [float(g.route(i,t,a) is None) if a!='WAIT' else sum(g.route(i,t,x) is None for x in g.task.allowed_routes)/3 for i in g.root]


def search(g,kind,model=None,collect=False,rng=None):
    initial=sorted(g.root,key=lambda i:(-sum(g.route(i,Q(0),a) is None for a in g.task.allowed_routes),i));selected={initial[0]};evaluations=0;iterations=0;data=[]
    for _ in g.root:
        iterations+=1;res=g.solve(tuple(sorted(selected)))
        if not res['viable']:return dict(viable=False,evaluations=evaluations,iterations=iterations,selected=len(selected)),data
        p=res['policies'];x=task_features(g,selected,p);s=structural(g,selected,p)
        if collect:
            y=[not g.replay(i,p.get(str(g.observation(i,Q(0)))))['accepted'] for i in g.root];data.append((x,torch.tensor(y,dtype=torch.float32),torch.tensor([i not in selected for i in g.root])))
        if model is not None:
            with torch.no_grad():score=model(x).squeeze(-1).tolist()
        else:score=[0.]*len(g.root)
        if kind=='random':order=list(g.root);rng.shuffle(order)
        elif kind=='fixed':order=list(g.root)
        elif kind=='structural':order=sorted(g.root,key=lambda i:(-s[i],i))
        elif kind=='learned':order=sorted(g.root,key=lambda i:(-score[i],i))
        else:order=sorted(g.root,key=lambda i:(-s[i],-score[i],i))
        # Selected worlds already replayed by g.solve. For unselected worlds,
        # stop only on an actual failure. Passing means EVERY omitted world passed.
        failed=None
        for i in order:
            if i in selected:continue
            evaluations+=1
            if not g.replay(i,p.get(str(g.observation(i,Q(0)))))['accepted']:failed=i;break
        if failed is None:return dict(viable=True,evaluations=evaluations,iterations=iterations,selected=len(selected)),data
        selected.add(failed)
    raise AssertionError('fair finite search exhausted')


def run(out,epochs):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);games=[make_game(51000+i) for i in range(200)];data=[]
    for i,g in enumerate(games[:140]):
        for kind in ('structural','random'):
            r,d=search(g,kind,collect=True,rng=random.Random(i));assert r['viable']==g.solve()['viable'];data+=d
    X=torch.stack([x for x,y,m in data]);Y=torch.stack([y for x,y,m in data]);M=torch.stack([m for x,y,m in data]);results=[]
    def evaluate(kind,m=None):
        rr=[]
        for g in games[140:]:
            r,_=search(g,kind,m);assert r['viable']==g.solve()['viable'];rr.append(r)
        return dict(verified_agreement=len(rr),viable=sum(r['viable'] for r in rr),**{k:statistics.mean(r[k] for r in rr) for k in ('evaluations','iterations','selected')})
    results.extend(dict(kind=k,**evaluate(k)) for k in ('fixed','structural'))
    for seed in (7,17,27):
        torch.manual_seed(seed);m=nn.Sequential(nn.Linear(26,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1));opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for ix in torch.randperm(len(X),generator=rng).split(32):
                z=m(X[ix]).squeeze(-1);mask=M[ix];
                if not mask.any():continue
                loss=nn.functional.binary_cross_entropy_with_logits(z[mask],Y[ix][mask]);opt.zero_grad();loss.backward();opt.step()
        for kind in ('learned','hybrid'):results.append(dict(seed=seed,kind=kind,**evaluate(kind,m)))
    r=dict(scope='DECLARED_FINITE_CANDIDATE_REPLAY_FEEDBACK_NOT_NATIVE',train_families=140,validation_families=60,candidate_queries=len(data),replayed_omitted_world_labels=int(M.sum()),failed_labels=int(Y[M].sum()),results=results,formal_sc=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=15);a=p.parse_args();run(a.output,a.epochs)
