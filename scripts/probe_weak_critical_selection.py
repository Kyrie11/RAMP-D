#!/usr/bin/env python3
"""Finite temporal task weak-coalition supervision vs complete membership.
Only declared exact game, not real traffic or Native verification. Holdout
families disjoint within this generated corpus. No default weight changes.
"""
import argparse,json,sys,statistics,random
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from run_task_policy_pilot import make_game,features,CriticalHead
from rampd_core.task_policy_search import root_teacher,verified_policy_search
from rampd_core.learning.planning_evidence import coalition_coverage_loss


def run(out,epochs=20):
    if epochs<1:raise ValueError('epochs')
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    games=[make_game(i+10000) for i in range(160)];teachers=[root_teacher(g) for g in games]
    X=torch.tensor([features(g) for g in games]).float();Y=torch.tensor([t[0] for t in teachers]).float()
    names=(*games[0].task.allowed_routes,'WAIT');queries=[{j:[tuple(map(int,c)) for c in t[1]['minimal_blocking_coalitions'].get(a,[])] for j,a in enumerate(names)} for t in teachers]
    counts=dict(train_queries=sum(bool(c) for q in queries[:120] for c in q.values()),validation_queries=sum(bool(c) for q in queries[120:] for c in q.values()),multiworld_validation_queries=sum(bool(c) and all(len(z)>1 for z in c) for q in queries[120:] for c in q.values()))
    def evaluate(orders):
        records=[]
        for j,(g,order) in enumerate(zip(games[120:],orders),120):
            v=verified_policy_search(g,order);full=g.solve();assert (v['status']=='VERIFIED_FINITE_POLICY')==full['viable']
            q=[c for c in queries[j].values() if c];cov=[]
            for k in (1,2,3,4):
                S=set(order[:k]);cov.append(sum(any(set(z)<=S for z in c) for c in q))
            records.append(dict(viable=full['viable'],status=v['status'],selected=len(v['selected']),iterations=len(v['iterations']),queries=len(q),covered=cov))
        denom=sum(r['queries'] for r in records)
        return dict(verified_agreement=len(records),viable=sum(r['viable'] for r in records),mean_selected=statistics.mean(r['selected'] for r in records),mean_iterations=statistics.mean(r['iterations'] for r in records),coalition_recall_at_k=[sum(r['covered'][i] for r in records)/denom if denom else None for i in range(4)])
    structural=[sorted(g.root,key=lambda i:(-sum(g.route(i,g.grid[0],a) is None for a in g.task.allowed_routes),i)) for g in games[120:]]
    results=[dict(kind='fixed',**evaluate([list(g.root) for g in games[120:]])),dict(kind='structural',**evaluate(structural))]
    for seed in (7,17,27):
        for kind in ('complete_membership','weak_one_coalition','weak_sampled_coalition'):
            torch.manual_seed(seed);m=CriticalHead();opt=torch.optim.AdamW(m.parameters(),lr=.004);g=torch.Generator().manual_seed(seed)
            rng=random.Random(seed);observed=[{j:rng.choice(c) for j,c in qs.items() if c} for qs in queries[:120]]
            # One observed witness coalition per blocked query. No negative
            # truth for all other worlds, including alternative witnesses.
            for _ in range(epochs):
                for ix in torch.randperm(120,generator=g).split(24):
                    z=m(X[ix]);terms=[]
                    if kind=='complete_membership':loss=torch.nn.functional.binary_cross_entropy_with_logits(z,Y[ix])
                    else:
                        for n,i in enumerate(ix.tolist()):
                            for j,c in queries[i].items():
                                if c:terms.append(coalition_coverage_loss(z[n,:,j],[observed[i][j] if kind=='weak_sampled_coalition' else c[0]],budget_weight=.25))
                        if not terms:continue
                        loss=torch.stack(terms).mean()
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
            with torch.no_grad():s=m(X[120:]).sigmoid().max(-1).values;orders=s.argsort(dim=1,descending=True,stable=True).tolist()
            results.append(dict(kind=kind,seed=seed,**evaluate(orders)))
            hybrid=[sorted(g.root,key=lambda i:(-sum(g.route(i,g.grid[0],a) is None for a in g.task.allowed_routes),-float(s[j,i]),i)) for j,g in enumerate(games[120:])]
            results.append(dict(kind=kind+'_structural_tie',seed=seed,**evaluate(hybrid)))
    result=dict(scope='DECLARED_EXACT_TEMPORAL_GAME_ROOT_COALITION_DIAGNOSTIC',train_families=120,validation_families=40,epochs=epochs,counts=counts,results=results,formal_sc=False,training_allowed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);a=p.parse_args();print(run(a.output,a.epochs))
