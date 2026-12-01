#!/usr/bin/env python3
"""Lazy Native verification of a fixed complete public policy family.
Compare actual replay calls with exhaustive cells. No precomputed coverage
matrix for selection. Full support always required for positive authorization.
"""
import argparse,json,sys,time
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from train_curve_task_heads import TaskHeads
from rampd_core.curved_branch_reference import INITIAL,PREFIX,TAILS,WORLDS,verify_path,solve,generate
from rampd_core.planning_coverage import lazy_verified
from rampd_core.datasets.factual_dataset import file_sha
from replay_curved_execution import run as execute

def run(certpath,task_dir,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);certs=json.loads(certpath.read_text());t=json.loads((task_dir/'summary.json').read_text());
    if t['certificate_sha256']!=file_sha(certpath) or t['label_sha256']!=file_sha(task_dir/'labels.jsonl'):raise ValueError('task identity')
    m=TaskHeads();m.load_state_dict(torch.load(task_dir/'weights.pt',weights_only=True,map_location='cpu'));m.eval();reports={}
    if set(certs)!={'prefix',*TAILS} or len(certs['prefix'])!=1:raise ValueError('certificate roster')
    for receipt in (1,2):
        opts=list(product(TAILS,repeat=2)) if receipt==1 else [(w,w) for w in TAILS];policies={f'{a}/{b}':dict(zip(WORLDS,(a,b))) for a,b in opts};keys=list(policies)
        xs=[[1.13/2,receipt/4,4/5,float(a=='upper'),float(b=='upper'),.25/4,.375/4,1/4,3/4] for a,b in opts]
        with torch.no_grad():scores=m(torch.tensor(xs))[0].tolist()
        priority=sorted(keys,key=lambda p:-scores[keys.index(p)]);worlds=list(WORLDS)
        def oracle():
            cache={};prefix={};stats={'prefix_native_paths':0,'tail_native_paths':0}
            def verify(w,p):
                if w not in prefix:prefix[w]=verify_path(INITIAL,certs['prefix'],[PREFIX],w);stats['prefix_native_paths']+=1
                o=policies[p][w]
                if (w,o) not in cache:cache[w,o]=verify_path(certs['prefix'][0]['endpoint'],certs[o],TAILS[o],w,Q(1),True);stats['tail_native_paths']+=1
                pre,c=prefix[w],cache[w,o];v='PASS' if pre['ok'] and c['ok'] else 'FAIL' if c['endpoint_collision_proved'] else 'UNKNOWN'
                rows=pre['rows']+c['rows'];return dict(verdict=v,margins=dict(road=min(z['road_lower'] for z in rows),collision=min(z['collision_lower'] for z in rows)) if v=='PASS' else None,completion=4 if v=='PASS' else None)
            return verify,stats
        # Actual replay measured separately for each search order; no warm cache.
        comparisons={}
        for name,order in [('score',priority),('reverse_score',list(reversed(priority))),('unranked',keys)]:
            verify,stats=oracle();start=time.perf_counter();r=lazy_verified(worlds,order,verify);comparisons[name]=dict(**r,**stats,seconds=time.perf_counter()-start)
        verify,stats=oracle();start=time.perf_counter();table={p:{w:verify(w,p) for w in worlds} for p in keys};full=dict(**stats,seconds=time.perf_counter()-start,cells=len(keys)*len(worlds));valid=[p for p in keys if all(c['verdict']=='PASS' for c in table[p].values())]
        for c in comparisons.values():
            if valid and c['policy'] not in valid or not valid and c['policy'] is not None:raise AssertionError('lazy/exhaustive mismatch')
            if c['policy']:
                ref=table[c['policy']];assert c['certified_component_minima']=={k:min(q['margins'][k] for q in ref.values()) for k in ('road','collision')}
        verify,_=oracle();short=lazy_verified(worlds,priority,verify,budget=1);assert short['status']=='UNKNOWN_BUDGET'
        if receipt==1:
            # Full SC kernel replay remains an independent authorization step,
            # and execution is for the exact policy that passed it.
            r=comparisons['score'];assert r['policy']=='upper/lower';proof=solve(certs);assert proof['status']=='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY';execution=execute(certs,out/'execution');completed=len(execution['episodes'])
        else:completed=0
        reports[str(receipt)]=dict(comparisons=comparisons,exhaustive=full,exhaustive_feasible=valid,table=table,budget_one=short,scores=dict(zip(keys,scores)),executed_episodes=completed)
    # Complete discrete prefix-length lattice for the declared straight-prefix,
    # fixed-three-second-tail family. n=0 or n=2 disjoint terminal x; n>=2
    # exceeds deadline 4. This does NOT prove general continuous deferral.
    lattice=[]
    for n in (0,1,2):
        pre=generate(INITIAL,[PREFIX]*n);end=pre[-1]['endpoint'] if pre else INITIAL
        for o,controls in TAILS.items():
            z=generate(end,controls);x=z[-1]['endpoint'][0];lattice.append(dict(prefix_ticks=n,option=o,completion=n+3,terminal_x=x,deadline_excluded=n+3>4,terminal_x_disjoint=x[1]<7.7 or x[0]>8.3))
    assert all(r['terminal_x_disjoint'] for r in lattice if r['prefix_ticks']==0) and all(r['deadline_excluded'] for r in lattice if r['prefix_ticks']==2)
    result=dict(scope='LAZY_NATIVE_FIXED_PUBLIC_POLICY_FAMILY_ONLY',reports=reports,prefix_lattice=lattice,finite_prefix_class=dict(domain='NONNEGATIVE_INTEGER_STRAIGHT_PREFIX_TICKS_THEN_ONE_OF_TWO_THREE_SECOND_TAILS',early_deferral_interval_s=[1,1],late_status='INFEASIBLE_IN_THIS_FIXED_DURATION_CLASS',late_deferral=None,general_deferral=None),general_deferral_authorized=False,formal_sc=False,full_joint_training_allowed=False,certificate_sha256=file_sha(certpath),weights_sha256=file_sha(task_dir/'weights.pt'));(out/'summary.json').write_text(json.dumps(result,indent=2));print({k:{n:(x['status'],x['checks'],x['tail_native_paths']) for n,x in v['comparisons'].items()} for k,v in reports.items()});return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.certificates,a.task_dir,a.output)
