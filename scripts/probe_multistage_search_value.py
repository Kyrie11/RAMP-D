#!/usr/bin/env python3
"""Actual Native search feedback and reused timing evidence from one new mission.
No full-support physical impossibility or general continuous Ddefer labels."""
import argparse,json,sys,random,math,time,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import search,synthesize
from rampd_core.learning.multistage_search_value import budget_selector,discovery_targets
from rampd_core.curved_branch_reference import INITIAL,GEOM
from probe_multistage_velocity_planner import task_and_bank

def nominal_penalty(t,w,p):
    # For this straight task only, cheap sampled center trajectory. Not proof.
    x=0.;v=2.;a=0.;err=0.;dt=.125
    for k,u in enumerate(p):
        for j in range(8):
            x+=v*dt+.5*a*dt*dt+u[0]*dt**3/6;v+=a*dt+.5*u[0]*dt**2;a+=u[0]*dt;tm=k+(j+1)*dt
            for r in t['worlds'][w]['resource_windows']:
                from fractions import Fraction
                if x+3>=r['x'][0] and x-1<=r['x'][1] and not float(Fraction(r['open']))<=tm<=float(Fraction(r['close'])):err+=1
    for z,(lo,hi) in zip((x,0.,0.,v,a,0.),t['goal']):err+=10*max(lo-z,0,z-hi)
    return err

def run(source,out):
    out.mkdir(parents=True,exist_ok=False);t,bank=task_and_bank();worlds=tuple(t['worlds']);data=json.loads((source/'root.json').read_text())['full'];records=data['records'];verdicts={(r['world'],tuple(tuple(u) for u in r['path'])):r['status'] for r in records}
    if set(verdicts)!={(w,p) for w in worlds for p in bank}:raise ValueError('complete actual teacher table required')
    # Recompute actual candidate outcomes for source binding, do not train on
    # a validation task or treat UNKNOWN as physical infeasibility.
    replay=search(t,INITIAL,worlds,0,bank,first=False);actual={(r['world'],r['path']):r['status'] for r in replay['records']}
    if actual!=verdicts:raise ValueError('teacher replay mismatch')
    teacher=[];randomizer=random.Random(7721)
    for rep in range(4):
        order=list(verdicts);randomizer.shuffle(order)
        for k in (0,4,8,12,16):
            observed=set(order[:k]);n,labels=discovery_targets(t,worlds,verdicts,observed)
            for (w,p),y in labels.items():teacher.append(dict(family='velocity4_one_family',trace=rep,observed=[dict(world=c[0],path=c[1],status=verdicts[c]) for c in sorted(observed)],world=w,path=p,target=y,training_allowed=False,formal_sc=False,scope='DISCOVERY_PROGRESS_UNDER_FIXED_COMPLETE_CANDIDATE_TABLE'))
    # Same physical table, reuse for observation schedule stress rather than
    # integrate again: only the public history partition changes.
    passed=[(r['world'],tuple(tuple(u) for u in r['path']),r['margin'],sum(u[0]**2+u[1]**2 for u in r['path'])) for r in records if r['status']=='PASS'];grid=[]
    for delay in range(1,7):
        task=copy.deepcopy(t)
        for w,z in task['worlds'].items():z['observations']=['SILENCE']*(delay-1)+[w]+['SILENCE']*(6-delay)
        r=synthesize(task,worlds,passed,0);grid.append(dict(receipt_grid=delay,certified=r is not None,physical_task_status='CERTIFIED_IN_BANK' if r else 'UNKNOWN',scope='FIXED_BANK_OBSERVATION_SCHEDULE_NOT_DDEFER'))
    results=[]
    for seed in (0,7,17):
        paths=list(bank)
        if seed:random.Random(seed).shuffle(paths)
        penalties={(w,p):nominal_penalty(t,w,p) for w in worlds for p in paths}
        for mode in ('fixed','cheap','adaptive'):
            start=time.perf_counter();sel=None if mode=='fixed' else (lambda rem,seen:min(rem,key=lambda c:penalties[c])) if mode=='cheap' else budget_selector(t,worlds,penalties)
            r=search(t,INITIAL,worlds,0,paths,max_checks=12,first=True,selector=sel);results.append(dict(seed=seed,mode=mode,status=r['status'],checks=r['checks'],integrations=r['integrations'],seconds=time.perf_counter()-start))
    (out/'teacher.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in teacher));summary=dict(scope='ONE_DECLARED_TASK_BANK_DISCOVERY_NOT_GENERALIZATION',teacher_rows=len(teacher),positive_progress=sum(r['target']['discovery_progress']>0 for r in teacher),candidate_records=len(records),observation_grid=grid,results=results,formal_sc=False,training_allowed=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
