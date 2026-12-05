#!/usr/bin/env python3
"""Independent replay of each recorded authorization and numerical execution."""
import argparse,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import verify_candidate,check_public
from rampd_core.curved_branch_reference import digest
from replay_curved_execution import plant

def run(source,out):
    s=json.loads((source/'summary.json').read_text())
    for p,h in s['hashes'].items():
        if hashlib.sha256((source/p).read_bytes()).hexdigest()!=h:raise ValueError('source hash')
    b=json.loads((source/'task.json').read_text());t=b['task'];eps=json.loads((source/'episodes.json').read_text());allworlds=tuple(t['worlds']);checks=cycles=inherit=0;public={};seen=set()
    for ep in eps:
        w=ep['world'];history=[];initial=b['initial'];point=b['point'];prior=None
        if w not in allworlds or w in seen or len(ep['trace'])!=t['horizon']:raise ValueError('episode roster')
        seen.add(w)
        for k,row in enumerate(ep['trace']):
            support=tuple(v for v in allworlds if t['worlds'][v]['observations'][:k]==history);pol=row['policy']
            if row['offset']!=k or row['initial']!=initial or digest(pol)!=row['policy_digest'] or set(pol)!=set(support):raise ValueError('policy context')
            check_public(t,support,{v:z['path'] for v,z in pol.items()},k)
            if row['status']=='INHERITED_DECLARED_TASK_SUFFIX':
                if prior is None or digest(pol)!=digest({v:dict(path=prior[v]['path'][1:],certificates=prior[v]['certificates'][1:]) for v in support}):raise ValueError('not exact inherited tail')
                inherit+=1
            else:
                if row['status']!='CERTIFIED_DECLARED_TASK_SUFFIX':raise ValueError('unexpected authorization')
                for v,z in pol.items():
                    if verify_candidate(t,initial,z['path'],z['certificates'],v,k)['status']!='PASS':raise ValueError('full policy replay')
                    checks+=1
            u=row['control'];c=row['certificate']
            if any(z['path'][0]!=u or z['certificates'][0]!=c for z in pol.values()):raise ValueError('public first control')
            key=(k,tuple(history));signature=digest([initial,u]);old=public.setdefault(key,signature)
            if old!=signature:raise ValueError('cross episode nonanticipativity')
            samples={};x,_=plant(point,u,(0.,0.),c,public_samples=samples)
            if x!=row['endpoint'] or digest({str(k):v for k,v in samples.items()})!=digest(row['public_samples']):raise ValueError('numeric execution replay')
            obs=t['worlds'][w]['observations'][k]
            if obs!=row['observation']:raise ValueError('public observation mismatch')
            history.append(obs);nextsupport=[v for v in allworlds if t['worlds'][v]['observations'][:k+1]==history]
            if row['post']['support']!=nextsupport or row['post']['remaining_steps']!=t['horizon']-k-1 or row['post']['task_completed']!=(k+1==t['horizon']):raise ValueError('post support/rank')
            initial=c['endpoint'];point=x;prior=pol;cycles+=1
    if seen!=set(allworlds):raise ValueError('incomplete execution roster')
    report=dict(scope='INDEPENDENT_DECLARED_TASK_REPLAY',episodes=len(seen),cycles=cycles,fresh_full_policy_world_replays=checks,exact_inherited=inherit,public_history_cells=len(public),formal_sc=False,online_allowed=False);out.write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
