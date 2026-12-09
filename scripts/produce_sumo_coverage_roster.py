#!/usr/bin/env python3
"""Explicit geometry-holdout SUMO mechanism pilot. Plan separately from capture.
No post-hoc selection on intervention magnitude; retain all failure reasons.
"""
import argparse,json,sys,traceback,shutil
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from probe_sumo_crossing_intervention import capture
from rampd_core.datasets.split_manifest import canonical_digest

def plan():
    rows=[]
    for variant in ('perpendicular','turn','merge'):
        for angle,split in ((70,'training'),(90,'training'),(110,'training'),(60,'validation'),(120,'validation')):
            for j in range(2):
                seed=5100+len(rows);rows.append(dict(id=f'{variant}_{angle}_{j}',split=split,variant=variant,angle_deg=angle,seed=seed,distance=18+8*j,cross_distance=24-6*j,follow_spacing=11+6*j,cross_max_speed=6+2*j,steps=240,delay=0,extra=30+20*j))
    return rows

def run(out,execute=False):
    if execute:
        if not shutil.which('sumo') or not shutil.which('netconvert'):raise RuntimeError('SUMO and netconvert required for execute')
        import traci
    out=Path(out);out.mkdir(parents=True,exist_ok=False);r=plan();(out/'roster.json').write_text(json.dumps(dict(scope='PREDECLARED_JUNCTION_GEOMETRY_HOLDOUT_PILOT',rows=r,digest=canonical_digest(r),training_allowed=False),indent=2))
    if not execute:return dict(planned=len(r),captured=0)
    successes={'training':[],'validation':[]};failures=[]
    with (out/'admission.jsonl').open('x') as f:
        for x in r:
            d=out/x['id'];kw={k:v for k,v in x.items() if k not in ('id','split')}
            try:
                capture(d,**kw);successes[x['split']].append(str(d.resolve()));z=dict(id=x['id'],split=x['split'],status='CAPTURE_REPLAY_PASS')
            except Exception as exc:
                z=dict(id=x['id'],split=x['split'],status='CAPTURE_OR_REPLAY_FAILED',error_type=type(exc).__name__,reason=str(exc));failures.append(z);(out/(x['id']+'.error.txt')).write_text(traceback.format_exc())
            f.write(json.dumps(z)+'\n');f.flush()
    result=dict(scope='JUNCTION_COVERAGE_PILOT_NOT_COMPLETE_LABEL_RELEASE',attempts=len(r),successes=successes,failures=failures,training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args();print(run(a.output,a.execute))
