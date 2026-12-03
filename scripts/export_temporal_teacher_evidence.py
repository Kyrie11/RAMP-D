#!/usr/bin/env python3
"""Replay archived finite safe-wait tasks; export information-cell evidence at
critical event anchors. Only this declared route class; never physical margin
or general D_defer. Source facts and targets kept separate."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from run_task_policy_pilot import make_game
from probe_temporal_teacher_reuse import evidence
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

def run(src,out):
    old=list(map(json.loads,(src/'teacher.jsonl').open()));s=json.loads((src/'summary.json').read_text())
    if len(old)!=240 or s['train']!=180 or s['validation']!=60 or s['scope']!='DECLARED_SAFE_WAIT_NOT_CONTINUOUS_MARGIN_OR_GENERAL_DEFERRAL':raise ValueError('archived task roster')
    out.mkdir(parents=True,exist_ok=False);counts=Counter();p=out/'cell_evidence.jsonl'
    with p.open('x') as f:
        for i,r in enumerate(old):
            g=make_game(34000+i);fresh=evidence(g)
            if fresh!=r or g.independent_refined_grid()['viable']!=r['viability']:raise ValueError('temporal replay mismatch')
            split='training' if i<180 else 'validation';counts[split+'/families']+=1
            source=dict(task=dict(goal=g.task.goal,deadline=str(g.task.deadline),allowed_routes=list(g.task.allowed_routes)),worlds=[dict(id=w.name,receipt=None if w.receipt is None else str(w.receipt),message=w.message,routes=[dict(name=z.name,resource=z.resource,open=str(z.open),close=str(z.close),traversal=str(z.traversal),tail=str(z.tail)) for z in w.routes]) for w in g.worlds]);sd=canonical_digest(source)
            for k,t in enumerate(g.grid):
                for B in g.groups(g.root,t):
                    acts=g.actions(B,k);latest=max((u for j,u in enumerate(g.grid) if j>=k and all(g.actions(C,j) for C in g.groups(B,u))),default=None)
                    # Last feasible event-grid point in this restricted model;
                    # no monotonic assumption outside safe staging.
                    critical=g.criticality(B,k);assert set(critical['full_actions'])==set(acts)
                    q=dict(schema='rampd.finite_cell_evidence.v1',family=34000+i,split=split,source_digest=sd,inputs=dict(source=source,anchor=str(t),public_history=list(g.observation(B[0],t)),support=[g.worlds[j].name for j in B]),targets=dict(viability=int(bool(acts)),viability_scope='COMPLETE_DECLARED_SAFE_WAIT_ROUTE_CLASS',feasible_actions=list(acts),latest_forced_wait_grid_point=None if latest is None else str(latest),physical_margin=None,general_deferral=None,critical_roles=critical),training_allowed=False,formal_sc=False)
                    q['digest']=canonical_digest(q);f.write(json.dumps(q,allow_nan=False)+'\n');counts[split+'/cells']+=1;counts[split+'/positive']+=bool(acts);counts[split+'/wait_deadline']+=latest is not None;counts[split+'/blocked_action_queries']+=len(critical['minimal_blocking_coalitions']);counts[split+'/joint_blocking_witnesses']+=sum(len(c)>1 for cs in critical['minimal_blocking_coalitions'].values() for c in cs)
    report=dict(scope='REPLAYED_DECLARED_INFORMATION_CELLS_NOT_NATIVE',source_teacher_sha256=file_sha(src/'teacher.jsonl'),source_summary_sha256=file_sha(src/'summary.json'),output_sha256=file_sha(p),counts=dict(counts),physical_margin_count=0,general_deferral_count=0,training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
