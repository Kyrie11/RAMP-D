#!/usr/bin/env python3
"""Actual Native four-world velocity-changing task, numeric 10Hz execution."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import search,ResourceExecution,check_public
from rampd_core.curved_branch_reference import INITIAL,digest
from replay_curved_execution import plant


def task_and_bank():
    worlds={}
    for i in range(4):
        late=i<2
        worlds[str(i)]=dict(observations=['SILENCE','late' if late else 'early',f'leaf{i}','SILENCE','SILENCE','SILENCE'],obstacles=[],resource_windows=[dict(id='r1',x=[5.2,5.5],open='19/16',close='6'),dict(id='r2',x=[7.,7.4],open='89/32' if late else '0',close='6' if late else '11/2')])
    task=dict(horizon=6,worlds=worlds,road=[[-2,16],[-3,3]],goal=[[7.9,11.8],[-.5,.5],[-.1,.1],[1.8,2.2],[-.01,.01],[-.01,.01]],declared_complete=True)
    def p(us):return tuple((float(u),0.) for u in us)
    paths=[p(u) for u in ([0]*6,[-.5,.5,0,.5,-.5,0],[-1,1,0,0,0,0],[-1,1,0,1,-1,0],[-1,1,1,-1,0,0])]
    return task,paths


def run(out):
    out.mkdir(parents=True,exist_ok=False);t,bank=task_and_bank();support=tuple(t['worlds']);initial=INITIAL;pt=[0.,0.,0.,2.,0.,0.]
    full=search(t,initial,support,0,bank,first=False);assert full['completion_certified'];check_public(t,support,{w:z['path'] for w,z in full['policy'].items()},0)
    import copy
    delayed=copy.deepcopy(t)
    for w,z in delayed['worlds'].items():z['observations'][1]='SILENCE'
    late=search(delayed,initial,support,0,bank,first=False);assert not late['completion_certified']
    safety=search(t,initial,support,0,[bank[2]],allow_safety_only=True);assert safety['status']=='CERTIFIED_SAFETY_ONLY_1S' and not safety['completion_certified']
    zero=search(t,initial,support,0,bank,max_checks=0,allow_safety_only=True);assert zero['policy'] is None and zero['status']=='UNKNOWN' and zero['checks']==0
    episodes=[]
    for truth in support:
        eng=ResourceExecution(t,initial,pt);trace=[];x=pt
        while eng.offset<t['horizon']:
            k=eng.offset;r=eng.plan([p[k:] for p in bank],max_checks=0 if k==3 else None,first=True);assert r['policy'] is not None
            samples={};x,_=plant(x,r['control'],(0.,0.),r['certificate'],public_samples=samples)
            ob=t['worlds'][truth]['observations'][k];post=eng.observe(k+1,x,ob)
            trace.append(dict(offset=k,initial=r['certificate']['initial'],status=r['status'],control=r['control'],policy=r['policy'],policy_digest=digest(r['policy']),certificate=r['certificate'],endpoint=x,public_samples=samples,observation=ob,post=post,checks=r['checks'],integrations=r['integrations'],elapsed_s=r['elapsed_s']))
        episodes.append(dict(world=truth,trace=trace,completed=trace[-1]['post']['task_completed']))
    (out/'task.json').write_text(json.dumps(dict(task=t,initial=initial,point=pt,bank=bank),indent=2));(out/'root.json').write_text(json.dumps(dict(full=full,late=late,safety=safety,zero=zero),indent=2,allow_nan=False));(out/'episodes.json').write_text(json.dumps(episodes,allow_nan=False));summary=dict(scope='DECLARED_NUMERIC_NOT_CARLA_OR_GENERAL_SC',root=full['status'],delayed=late['status'],safety_only=safety['status'],worlds=len(support),episodes=len(episodes),completed=sum(x['completed'] for x in episodes),cycles=sum(len(e['trace']) for e in episodes),inherited=sum(r['status'].startswith('INHERITED') for e in episodes for r in e['trace']),nonzero_jerk_cycles=sum(r['control'][0]!=0 for e in episodes for r in e['trace']),root_checks=full['checks'],root_integrations=full['integrations'],root_status_counts={s:sum(r['status']==s for r in full['records']) for s in ('PASS','FAIL','UNKNOWN')},hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.json')},formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
