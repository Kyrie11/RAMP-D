#!/usr/bin/env python3
"""Fresh offline verification of declared state-cycle output; no CARLA authority."""
import argparse,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import verify_candidate,check_public
from rampd_core.curved_branch_reference import digest,box
from replay_curved_execution import plant

def run(source):
 p=source/'episodes.json';es=json.loads(p.read_text());s=json.loads((source/'summary.json').read_text());cycles=checks=completed=0
 for e in es:
    t=e['task'];initial=e['initial'];point=[sum(q)/2 for q in initial];support=tuple(t['worlds']);prior=None;clock=None
    for k,r in enumerate(e['records']):
        if r['offset']!=k or r['initial']!=initial or set(r['work']['support'])!=set(support):raise ValueError('context')
        if 'support_inputs' in r:
            from rampd_core.public_task_support import bind_public_task
            kwargs=dict(r['support_inputs']);kwargs.pop('mission_start');t=bind_public_task(e['task'],offset=k,**kwargs)['task']
            if t is None or digest(t)!=r['bound_task_digest'] or digest(t)!=digest(r['bound_task']):raise ValueError('public support replay')
            if r['status'].startswith('INHERITED'):raise ValueError('inheritance across changed public support')
        pol=r['policy'];cycles+=1
        if pol is None:
            if k!=len(e['records'])-1 or e['completed']:raise ValueError('unverified continuation')
            break
        check_public(t,support,{w:z['path'] for w,z in pol.items()},k)
        if r['status'].startswith('INHERITED') and (prior is None or digest(pol)!=digest({w:dict(path=z['path'][1:],certificates=z['certificates'][1:]) for w,z in prior.items()})):raise ValueError('inheritance')
        for w,z in pol.items():
            if verify_candidate(t,initial,z['path'],z['certificates'],w,k)['status']!='PASS':raise ValueError('fresh verification')
            checks+=1
        c=next(iter(pol.values()))['certificates'][0];u=r['control'];samples={};point,_=plant(point,u,(0.,0.),c,public_samples=samples)
        if digest({str(k):v for k,v in samples.items()})!=digest(r['numeric_samples']):raise ValueError('numeric sample replay')
        if any(q['received_time_s']<q['source_time_s'] or q['age_s']<0 for q in r['tracks']):raise ValueError('track clock')
        initial=c['endpoint'];prior=pol
    completed+=bool(e['completed'])
    if e['completed'] and (len(e['records'])!=t['horizon'] or not e['records'][-1]['post']['task_completed']):raise ValueError('terminal result')
 if cycles!=s['cycles'] or completed!=s['completed']:raise ValueError('summary')
 return dict(scope='FRESH_DECLARED_NUMERIC_REPLAY_NOT_CARLA_AUTHORITY',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),episodes=len(es),cycles=cycles,full_policy_world_replays=checks,completed=completed,online_allowed=False,formal_sc=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.source),indent=2))
