#!/usr/bin/env python3
"""Finite task critical-head training and complete-support policy replay."""
import argparse,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.task_policy_search import root_teacher,verified_policy_search,continuation_signature


def make_game(seed):
    rng=random.Random(seed);task=Task('destination',12,('A','B','COMMON'));worlds=[]
    for i in range(4):
        routes=[]
        for a,resource in [('A','left'),('B','right'),('COMMON','detour')]:
            if rng.random()<(.70 if a!='COMMON' else .55):
                op=rng.choice([0,1,2,3]);tr=rng.choice([2,3,4]) if a!='COMMON' else rng.choice([5,6,7]);cl=rng.choice([7,8,9,10,12]);routes.append(Route(a,resource,op,cl,tr,1))
        receipt=rng.choice([None,2,4,6,8]);message=None if receipt is None else rng.choice(['A','B'])
        worlds.append(World(str(i),tuple(routes),receipt,message))
    return CommitmentGame(worlds,task)

def features(g):
    # Descriptions of allowed hypotheses, not realized world, teacher labels or solved outcomes.
    x=[]
    for w in g.worlds:
        row=[]
        for name in g.task.allowed_routes:
            r=next((r for r in w.routes if r.name==name),None)
            row.extend([1,float(r.open)/12,float(r.close)/12,float(r.traversal)/12,float(r.tail)/12] if r else [0]*5)
        row.extend([w.receipt is not None,float(w.receipt or 0)/12,w.message=='A',w.message=='B']);x.append(row)
    return x

class CriticalHead(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Linear(19,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU());self.out=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):
        z=self.enc(x);return self.out(torch.cat([z,z.mean(1,keepdim=True).expand_as(z)],-1))

def run(output,seed=7):
    torch.manual_seed(seed);torch.set_num_threads(1);games=[make_game(i) for i in range(160)];teachers=[root_teacher(g) for g in games];X=torch.tensor([features(g) for g in games]).float();Y=torch.tensor([t[0] for t in teachers]).float();m=CriticalHead();opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for ep in range(60):
        for ix in torch.randperm(120).split(24):
            loss=nn.functional.binary_cross_entropy_with_logits(m(X[ix]),Y[ix]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():p=m(X[120:]).sigmoid();bce=float(nn.functional.binary_cross_entropy(p,Y[120:]));base=Y[:120].mean((0,1)).expand_as(p);base_bce=float(nn.functional.binary_cross_entropy(base,Y[120:]))
    rows=[]
    for j,g in enumerate(games[120:]):
        score=p[j].max(-1).values;order=score.argsort(descending=True).tolist();teacher=teachers[120+j][1];cover=tuple(int(v) for v in teacher['minimum_root_constraint_covers'][0]);full=g.solve();r={}
        # Stronger direct structural comparator: immediate blocks are exactly known
        # on each declared hypothesis; no offline coalition labels required.
        heuristic=sorted(g.root,key=lambda i:(-sum(g.route(i,g.grid[0],a) is None for a in g.task.allowed_routes),i))
        for name,rank in [('learned',order),('fixed',list(g.root)),('structural',heuristic)]:
            result=verified_policy_search(g,rank);assert (result['status']=='VERIFIED_FINITE_POLICY')==full['viable'];r[name]=dict(status=result['status'],iterations=len(result['iterations']),selected=len(result['selected']),initial_failed=len(result['iterations'][0]['failed_worlds']) if result['iterations'] else 0)
        sig=continuation_signature(g,cover);rows.append(dict(family=120+j,full_viable=full['viable'],root_cover=list(cover),future_cell_mismatch=sig['mismatch'],**r))
    output.mkdir(parents=True,exist_ok=False);torch.save(m.state_dict(),output/'critical.pt');(output/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));summary=dict(scope='DECLARED_FINITE_TASK_CRITICAL_HEAD_NOT_NATIVE',train_families=120,validation_families=40,BCE=bce,prior_BCE=base_bce,viable=sum(r['full_viable'] for r in rows),root_cover_future_mismatch=sum(r['future_cell_mismatch']>0 for r in rows),search={n:{'mean_selected':sum(r[n]['selected'] for r in rows)/len(rows),'mean_iterations':sum(r[n]['iterations'] for r in rows)/len(rows),'initial_counterexamples':sum(r[n]['initial_failed'] for r in rows)} for n in ('learned','fixed','structural')},formal_sc=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7);a=p.parse_args();run(a.output,a.seed)
