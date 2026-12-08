#!/usr/bin/env python3
"""Paired root CV history-off/on, same public returning prefix and hard support.
No claim of learned forecast or physical history correctness."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from probe_dynamic_task_value import families,forecast
from probe_multistage_search_value import nominal_penalty
from rampd_core.curved_branch_reference import INITIAL,digest
from rampd_core.multistage_resource_planner import search
from rampd_core.learning.multistage_search_value import budget_selector

def run(seconds=10.,max_checks=12,temporal=False):
    _,task,bank=next(x for x in families(True) if x[0]=='return');ws=tuple(task['worlds']);rows={};all_scores={}
    for enabled in (False,True):
        start=time.perf_counter();deadline=start+seconds;scores,work,meta=forecast(task,bank,None,'cv',0.,deadline,prefix_v2=True,return_history=True,history_on=enabled,history_timing=temporal)
        if set(scores)!=set(bank):raise ValueError('paired scoring incomplete')
        costs={(w,p):nominal_penalty(task,w,p)+max(0.,-scores[p]['score']) for w in ws for p in bank};r=search(task,INITIAL,ws,0,bank,first=True,max_checks=max_checks,soft_seconds=max(0.,deadline-time.perf_counter()),selector=budget_selector(task,ws,costs),stop_when_no_bundle=True)
        key='on' if enabled else 'off';all_scores[key]=scores;rows[key]=dict(scoring=work,scores=[dict(path=p,**v) for p,v in scores.items()],status=r['status'],certified=r['completion_certified'] and time.perf_counter()<=deadline,checks=r['checks'],integrations=r['integrations'],elapsed_s=time.perf_counter()-start,order=[dict(world=q['world'],path=q['path'],status=q['status']) for q in r['records']])
    for p in bank:
        if any(all_scores['on'][p][k]!=all_scores['off'][p][k] for k in ('cooccupancy_fraction','any_cooccupancy','proximity')):raise ValueError('non-history feature changed')
    return dict(scope='DECLARED_RETURN_PREFIX_CV_HISTORY_RANKING_NOT_LEARNED_REA_OR_CLEARANCE',task_digest=digest(task),rows=rows,temporal=temporal,nonzero_history=sum(q['reentry_overlap_upper']>0 for q in all_scores['on'].values()),same_order=rows['on']['order']==rows['off']['order'],training_allowed=False,formal_sc=False,physical_authorization=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=float,default=10.);p.add_argument('--max-checks',type=int,default=12);p.add_argument('--temporal',action='store_true');a=p.parse_args();r=run(a.budget,a.max_checks,a.temporal);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(r['nonzero_history'],r['same_order'])
