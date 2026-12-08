#!/usr/bin/env python3
"""Bounded, exact discrete decision teacher diagnostic; no general D_defer.
Uses distinct explicit worlds; known-route deadlines vs dynamic dispatch.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.finite_commitment_reference import BranchWorld
from rampd_core.learning.finite_decision_teacher import decision_teacher

def run(out):
    rows=[]
    for a in (1,3,6,None):
        for b in (2,5,8,None):
            for common in (None,10):
                W=[BranchWorld('a','A',8,3,a),BranchWorld('b','B',9,3,b)]
                rows.append(decision_teacher(W,common_travel=common))
    # Early class can commit before late ambiguous classes split. Full
    # separation need not precede all individual class deadlines.
    rows.append(decision_teacher([BranchWorld('a','A',5,2,1),BranchWorld('b','B',12,2,7),BranchWorld('c','A',12,2,7)]))
    report=dict(scope='FINITE_GRID_DIAGNOSTIC_ONLY',cases=len(rows),branch_feasible=sum(r['branch_policy_feasible'] for r in rows),full_viable=sum(r['full_finite_viable'] for r in rows),common_recovers=sum(r['full_finite_viable'] and not r['branch_policy_feasible'] for r in rows),known_start_but_no_dynamic_deferral=sum(r['known_branch_latest_start_ticks'] is not None and r['restricted_dynamic_deferral_ticks'] is None for r in rows),unbounded_separation=sum(r['separation_unbounded'] for r in rows),general_deferral_labels=0,training_allowed=False,formal_sc=False)
    out.mkdir(parents=True,exist_ok=False);(out/'rows.json').write_text(json.dumps(rows,indent=2));(out/'summary.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.output))
