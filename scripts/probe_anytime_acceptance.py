#!/usr/bin/env python3
"""Declared one-world diagnostic: strictly better certificate can replace, worse cannot."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import ResourceExecution,suffix_quality
from rampd_core.curved_branch_reference import INITIAL
from probe_multistage_velocity_planner import task_and_bank

def run():
    t,b=task_and_bank();t['worlds']={'0':t['worlds']['0']};t['goal'][0]=[5.,14.];t['worlds']['0']['resource_windows']=[dict(id='r1',x=[5.2,5.5],open='0',close='6'),dict(id='r2',x=[7.,7.4],open='0',close='6')]
    pt=[sum(x)/2 for x in INITIAL];c=[]
    for path in (b[0],b[1]):
        e=ResourceExecution(t,INITIAL,pt);r=e.plan([path]);assert r['completion_certified'];q=e.pending;c.append((suffix_quality(q['policy'],q['quality']),path))
    c.sort();assert c[0][0]<c[1][0];e=ResourceExecution(t,INITIAL,pt);assert e.plan([c[0][1]])['completion_certified'];upgrade=e.refine_pending([c[1][1]],soft_seconds=20.);assert upgrade['accepted'];after=e.pending;downgrade=e.refine_pending([c[0][1]],soft_seconds=20.);assert not downgrade['accepted'] and e.pending==after;late=e.refine_pending([c[0][1]],soft_seconds=0.);assert not late['accepted'] and e.pending==after
    def compact(r):return {k:v for k,v in r.items() if k!='certificate'}
    return dict(status='PASS',scope='ONE_DECLARED_FIXED_TASK_NOT_GENERAL_OR_HARD_REALTIME',upgrade=compact(upgrade),downgrade=compact(downgrade),zero_budget=compact(late),formal_sc=False,online_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run();a.output.write_text(json.dumps(r,indent=2));print(r)
