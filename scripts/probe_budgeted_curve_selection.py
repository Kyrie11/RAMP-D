#!/usr/bin/env python3
"""Fresh declared continuous tasks, same full support and candidate family.
2x2 ranking ablation, NOT real REA or final closed-loop ablation.
"""
import argparse,copy,json,sys,statistics,time,hashlib,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.rolling_curve_planner import select_verified
from rampd_core.curved_branch_reference import INITIAL,digest
from probe_native_lazy_policy_search import scenarios,nominal_endpoint
from probe_rolling_curve_planner import candidates
from probe_native_curve_feedback import features
from rampd_core.learning.public_cell_order import compatible_cell_order

def structural(w,p):
    x,y,h=nominal_endpoint(list(p[1:]));ob=w['obstacle'];cx=x+3*math.cos(h);cy=y+3*math.sin(h)
    # Nominal footprint proxy only: choose the corner toward the obstacle.
    sign=1 if sum(ob[1])>=0 else -1;cx-=sign*math.sin(h);cy+=sign*math.cos(h)
    return max(max(lo-z,z-hi) for z,(lo,hi) in zip((cx,cy),ob))

def run(a):
    torch.set_num_threads(1);s=json.loads((a.source/'summary.json').read_text());p=a.source/'candidate_world.jsonl'
    if s['scope']!='REPLAYED_FINITE_CONTINUOUS_TRAINING_EVIDENCE' or hashlib.sha256(p.read_bytes()).hexdigest()!=s['hashes'][p.name]:raise ValueError('training evidence binding')
    rows=[]
    for r in map(json.loads,p.read_text().splitlines()):
        if r['digest']!=digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('row identity')
        if r['targets']['candidate_path_verdict']!='UNKNOWN':rows.append(r)
    X=torch.tensor([features(r['inputs']['hypothesis'],r['inputs']['candidate']) for r in rows]);Y=torch.tensor([float(r['targets']['candidate_path_verdict']=='PASS') for r in rows]);torch.manual_seed(7)
    m=nn.Sequential(nn.Linear(X.shape[1],16),nn.SiLU(),nn.Linear(16,1));opt=torch.optim.AdamW(m.parameters(),lr=.01)
    for _ in range(a.epochs):
        loss=nn.functional.binary_cross_entropy_with_logits(m(X).flatten(),Y);opt.zero_grad();loss.backward();opt.step()
    tasks=[]
    # Novel asymmetric geometry and release clocks. Both receipt conditions stay in same family.
    for f,t,ws in scenarios(8):
        k=int(f.rsplit('_',1)[1]);ws=copy.deepcopy(ws)
        for w,z in ws.items():
            off=(.035,.065,-.045,.085)[k]*(1 if w=='upper' else -.6)
            z['obstacle']=[[v+.025*(k+1) for v in z['obstacle'][0]],[v+off for v in z['obstacle'][1]]]
            z['opens']='1/2' if w=='upper' else '5/8'
        tasks.append(('fresh_'+f,t,ws))
    results=[];full=[]
    for f,t,ws in tasks:
        paths=candidates(tuple(ws));cells=[(w,p) for p in paths for w in ws];reference=select_verified(INITIAL,ws,tuple(ws),0,t,paths);full.append(dict(family=f,receipt=t,status=reference['status'],margin=reference.get('margin'),calls=reference['calls'],integrations=reference['integration_calls']))
        with torch.no_grad(): scores={c:float(m(torch.tensor(features(ws[c[0]],c[1]))).sigmoid()) for c in cells}
        geo={c:structural(ws[c[0]],c[1]) for c in cells}
        # Both channels are heuristics, not predicted real world probabilities.
        for budget in a.budgets:
            for kind in ('fixed','geometry','learned','hybrid','compatible_geometry','compatible_hybrid'):
                order=cells if kind=='fixed' else sorted(cells,key=lambda c:-(geo[c] if kind=='geometry' else scores[c] if kind=='learned' else scores[c]+.5*geo[c]))
                if kind.startswith('compatible_'):
                    order=compatible_cell_order(ws,paths,{c:geo[c] if kind=='compatible_geometry' else scores[c]+.5*geo[c] for c in cells},t)
                t0=time.perf_counter();r=select_verified(INITIAL,ws,tuple(ws),0,t,paths,cell_order=order,max_checks=budget);elapsed=time.perf_counter()-t0
                accepted=r['policy'] is not None
                if accepted and reference['policy'] is None:raise AssertionError('budgeted false authorization')
                results.append(dict(family=f,receipt=t,budget=budget,kind=kind,accepted=accepted,full_accepted=reference['policy'] is not None,margin=r.get('margin'),reference_best_proxy=reference.get('best_certified_margin'),checks=r['calls'],integrations=r['integration_calls'],elapsed_s=elapsed))
    summary=[]
    for b in a.budgets:
        for kind in ('fixed','geometry','learned','hybrid','compatible_geometry','compatible_hybrid'):
            rr=[r for r in results if r['budget']==b and r['kind']==kind];summary.append(dict(budget=b,kind=kind,certified=sum(r['accepted'] for r in rr),full_certifiable=sum(r['full_accepted'] for r in rr),mean_checks=statistics.mean(r['checks'] for r in rr),mean_integrations=statistics.mean(r['integrations'] for r in rr),mean_search_s=statistics.mean(r['elapsed_s'] for r in rr)))
    out=dict(scope='DECLARED_FRESH_GEOMETRY_NATIVE_BUDGET_RANKING_NOT_REAL_REA',training_known=len(rows),training_families=sorted({r['family'] for r in rows}),validation_families=sorted({f for f,t,w in tasks}),reference=full,results=results,summary=summary,formal_sc=False,training_allowed=False,online_allowed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=40);p.add_argument('--budgets',type=int,nargs='+',default=[6,10]);run(p.parse_args())
