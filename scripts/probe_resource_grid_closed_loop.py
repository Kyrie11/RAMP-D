#!/usr/bin/env python3
"""Actual rolling dispatch on a complete declared multi-resource grid.
Statistics may be wrong/zero; only public histories prune independent support.
Not a continuous plant or CARLA. No real-world execution authorization.
"""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.datasets.split_manifest import canonical_digest

def run(source,output):
    p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'];episodes=[];zero=0;cycles=0;worst_checked=0
    for r in map(json.loads,p.read_text().splitlines()):
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('row digest')
        W=r['inputs']['worlds'];H=r['inputs']['horizon'];full=solve_resource_game(W,H)
        if canonical_digest(full)!=canonical_digest(r['targets']):raise ValueError('teacher replay')
        if not full['viability']:continue
        finishes=[]
        for actual in W:
            B=W;history=[];records=[]
            for t in range(H+1):
                history.append(actual['observations'][t]);B=[w for w in B if w['observations'][:t+1]==history];support=[w['id'] for w in B]
                if not B:raise ValueError('empty declared posterior')
                # extreme statistical error: only first prior has nonzero weight
                mass=int(W[0]['id'] in support);zero+=mass==0;cycles+=1
                q=solve_resource_game(W,H,selected=support,start=t)
                if not q['viability'] or len(q['root_actions'])!=1:raise ValueError('lost continuation')
                a=q['root_actions'][0]['action'];records.append(dict(t=t,history=list(history),support=support,statistical_mass=mass,action=a,remaining=H-t,optimal_completion=q['earliest_robust_completion']))
                if a=='WAIT':continue
                for w in B:
                    if a not in w['routes'] or any(not z['open']<=t+z['offset'] or t+z['offset']+z['duration']>min(z['close'],H) for z in w['routes'][a]):raise ValueError('dispatch violates independent support')
                finish=t+actual['routes'][a][-1]['offset']+actual['routes'][a][-1]['duration'];finishes.append(finish);episodes.append(dict(family=r['family'],actual=actual['id'],finish=finish,records=records));break
            else:raise ValueError('no terminal action')
        if max(finishes)!=full['earliest_robust_completion']:raise ValueError('rolling objective mismatch')
        worst_checked+=1
    # Independently compare all realized public histories across episodes.
    cells={}
    for e in episodes:
        for r in e['records']:
            k=(e['family'],tuple(r['history']));v=(r['action'],tuple(r['support']))
            if cells.setdefault(k,v)!=v:raise ValueError('nonanticipativity violation')
    output.mkdir(parents=True,exist_ok=False);(output/'episodes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in episodes));s=dict(scope='DECLARED_TWO_RESOURCE_ROLLING_GRID_NOT_CONTINUOUS',families=worst_checked,episodes=len(episodes),cycles=cycles,zero_statistical_posterior_cycles=zero,public_cells=len(cells),worst_completion_matches=worst_checked,formal_sc=False,training_allowed=False,online_allowed=False);(output/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
