#!/usr/bin/env python3
"""Task-conditioned finite policy search with independent complete support replay.
Prediction proposals are ordering only; missing policy branch is not physical FAIL.
"""
import argparse,json,hashlib,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.datasets.split_manifest import canonical_digest

def check(w,policy,H):
    for t in range(H+1):
        a=policy.get(tuple(w['observations'][:t+1]))
        if a is None:return 'MISSING_PUBLIC_BRANCH',None
        if a=='WAIT':continue
        rs=w['routes'].get(a)
        if not rs or any(not r['open']<=t+r['offset'] or t+r['offset']+r['duration']>min(r['close'],H) for r in rs):return 'ROUTE_BLOCKED',None
        return 'PASS',t+rs[-1]['offset']+rs[-1]['duration']
    return 'NO_TERMINAL',None

def structural(w,H):
    # Only declared option/resource windows, not labels or actual hidden truth.
    return sum(all(r['open']<=t+r['offset'] and t+r['offset']+r['duration']<=min(r['close'],H) for r in rs) for rs in w['routes'].values() for t in range(H+1))

def search(W,H,order,*,budget=None):
    by={w['id']:w for w in W}
    if not by or len(by)!=len(W) or len(order)!=len(by) or set(order)!=set(by) or (budget is not None and (type(budget)!=int or budget<0)):raise ValueError('complete verifier order required')
    support=[order[0]];checks=0;queries=0;trace=[]
    while True:
        q=solve_resource_game(W,H,selected=support);queries+=1
        if not q['viability']:return dict(status='FINITE_INFEASIBLE',completion=None,checks=checks,queries=queries,trace=trace)
        policy={tuple(p['history']):p['action'] for p in q['public_policy']};bad=None;finish=[]
        for wid in order:
            if budget is not None and checks>=budget:return dict(status='UNKNOWN',completion=None,checks=checks,queries=queries,trace=trace)
            v,t=check(by[wid],policy,H);checks+=1
            if v=='PASS' and t>q['earliest_robust_completion']:v='OBJECTIVE_COUNTEREXAMPLE'
            trace.append(dict(subset=list(support),candidate_policy=q['public_policy'],world=wid,outcome=v,completion=t,subset_bound=q['earliest_robust_completion']))
            if v!='PASS':bad=wid;break
            finish.append(t)
        if bad is None:
            if max(finish)!=q['earliest_robust_completion']:raise AssertionError('bound mismatch')
            return dict(status='FINITE_OPTIMAL',completion=max(finish),checks=checks,queries=queries,trace=trace)
        if bad in support:raise AssertionError('subset witness failed')
        support.append(bad)

def run(source,out):
    p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'];results=[];stats={};out.mkdir(parents=True,exist_ok=False)
    for r in map(json.loads,p.read_text().splitlines()):
        W=r['inputs']['worlds'];H=r['inputs']['horizon'];full=solve_resource_game(W,H);assert canonical_digest(full)==canonical_digest(r['targets'])
        modes={'fixed':[w['id'] for w in W],'structural':[w['id'] for w in sorted(W,key=lambda w:structural(w,H))],'reverse':[w['id'] for w in reversed(W)]}
        for k,order in modes.items():
            v=search(W,H,order);expected='FINITE_OPTIMAL' if full['viability'] else 'FINITE_INFEASIBLE';assert v['status']==expected and v['completion']==full['earliest_robust_completion'];limited=search(W,H,order,budget=4);lim8=search(W,H,order,budget=8);assert all(z['status']=='UNKNOWN' or (z['status']==expected and z['completion']==full['earliest_robust_completion']) for z in (limited,lim8))
            c=stats.setdefault(k,Counter());c['tasks']+=1;c['checks']+=v['checks'];c['queries']+=v['queries'];c['budget4_optimal']+=limited['status']=='FINITE_OPTIMAL';c['budget4_unknown']+=limited['status']=='UNKNOWN';c['budget8_optimal']+=lim8['status']=='FINITE_OPTIMAL';c['budget8_unknown']+=lim8['status']=='UNKNOWN';c.update(x['outcome'] for x in v['trace']);results.append(dict(family=r['family'],split=r['split'],mode=k,**v,limited=limited['status'],limited8=lim8['status']))
    (out/'search.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in results));s=dict(scope='DECLARED_GRID_CANDIDATE_SEARCH_FEEDBACK_NOT_CONTINUOUS_SC',stats=stats,formal_sc=False,training_allowed=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
