#!/usr/bin/env python3
"""Finite declared task stress matrix. Physical table computed once per family;
reuse only when changing deterministic public receipt schedule. Never treat
UNKNOWN as task infeasibility. Includes actual Native search cost profiling.
"""
import argparse,copy,json,sys,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,digest
from rampd_core.multistage_resource_planner import search,synthesize
from probe_multistage_velocity_planner import task_and_bank
from probe_multistage_search_value import nominal_penalty
from rampd_core.learning.multistage_search_value import minimum_prefix_bundle


def make_families():
    base,bank=task_and_bank()
    # These are different declared constraint mechanisms, not natural driving data.
    for name in ('ordered_windows','third_resource','moving_conflict','tight_goal'):
        t=copy.deepcopy(base)
        if name=='third_resource':
            for z in t['worlds'].values():z['resource_windows'].append(dict(id='r3',x=[7.7,8.0],open='0',close='6'))
        if name=='moving_conflict':
            for w,z in t['worlds'].items():
                # A bounded moving box; its possible overlap is checked by the
                # existing verifier, not treated as a new kind of resource.
                z['obstacles']=[dict(obstacle=[[8.,9.],[1.7,2.1]],obstacle_velocity=[[-.05,.05],[0.,0.]])]
        if name=='tight_goal':t['goal'][0]=[8.8,9.2]
        yield name,t,list(bank)

def run(out,limit):
    out.mkdir(parents=True,exist_ok=False);families=[];allrows=[]
    for index,(name,task,bank) in enumerate(make_families()):
        if index>=limit:break
        ws=tuple(task['worlds']);full=search(task,INITIAL,ws,0,bank,first=False)
        verdicts={(r['world'],r['path']):r['status'] for r in full['records']}
        if set(verdicts)!={(w,p) for w in ws for p in bank}:raise ValueError('incomplete physical table')
        passing=[(r['world'],r['path'],r['margin'],sum(u[0]**2+u[1]**2 for u in r['path'])) for r in full['records'] if r['status']=='PASS']
        variants=[]
        for delay in (1,2,3,4):
            t=copy.deepcopy(task)
            for w,z in t['worlds'].items():
                z['observations']=['SILENCE']*(delay-1)+[w]+['SILENCE']*(t['horizon']-delay)
            # Physical constraints and initial state unchanged. All full-path
            # checks are independent of observations, synthesis is not.
            s=synthesize(t,ws,passing,0) if passing else None
            v=minimum_prefix_bundle(t,ws,verdicts)
            if (s is not None)!=(v['status']=='FINITE_ORACLE_MINIMUM'):raise ValueError('table synthesis disagreement')
            variants.append(dict(receipt_step=delay,discoverable=s is not None,teacher=v,scope='SAME_PHYSICAL_FAMILY_NEW_PUBLIC_PARTITION'))
        penalties={(w,p):nominal_penalty(task,w,p) for w in ws for p in bank}
        cheap=search(task,INITIAL,ws,0,bank,first=True,max_checks=12,selector=lambda rem,seen:min(rem,key=lambda c:penalties[c]))
        family=dict(family=name,task=task,bank=bank,task_digest=digest(task),reference_records=full['records'],reference_certified=full['completion_certified'],reference_timing=full['timing_breakdown'],reference_seconds=full['elapsed_s'],cheap={k:cheap[k] for k in ('completion_certified','checks','integrations','elapsed_s','timing_breakdown')},public_variants=variants,training_allowed=False,formal_sc=False)
        families.append(family);(out/'families.json').write_text(json.dumps(families,indent=2,allow_nan=False));print(name,full['completion_certified'],cheap['completion_certified'],full['timing_breakdown'],flush=True)
    summary=dict(scope='DECLARED_CONSTRAINT_MECHANISM_MATRIX_NOT_NATURAL_TASK_DISTRIBUTION',families=len(families),physical_reference_certified=sum(f['reference_certified'] for f in families),cheap_certified=sum(f['cheap']['completion_certified'] for f in families),public_variants=sum(len(f['public_variants']) for f in families),public_variant_certified=sum(v['discoverable'] for f in families for v in f['public_variants']),training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=4);a=p.parse_args();print(run(a.output,a.limit))
