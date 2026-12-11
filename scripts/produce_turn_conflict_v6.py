#!/usr/bin/env python3
"""Small fixed roster to fill the missing responsive turning mechanism.
Existing turn zero-effect data stays untouched. No outcome-based selection."""
import argparse,json,sys,traceback,shutil
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from probe_sumo_crossing_intervention import capture
from export_sumo_crossing_views import run as export
from rampd_core.datasets.split_manifest import canonical_digest

def plan():
    return [dict(id=f'turn_conflict_{angle}_{j}',split=split,variant='turn_conflict',angle_deg=angle,seed=6200+i*2+j,distance=18+8*j,cross_distance=24-6*j,follow_spacing=11+6*j,cross_max_speed=6+2*j,steps=240,delay=0,extra=30+20*j) for i,(angle,split) in enumerate(((75,'training'),(105,'training'),(65,'validation'),(115,'validation'))) for j in range(2)]

def run(out,execute=False):
    if execute and (not shutil.which('sumo') or not shutil.which('netconvert')):raise RuntimeError('SUMO/netconvert required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=plan();(out/'roster.json').write_text(json.dumps(dict(rows=rows,digest=canonical_digest(rows),training_allowed=False),indent=2));ok={'training':[],'validation':[]};fail=[]
    if execute:
        with (out/'admission.jsonl').open('x') as f:
            for r in rows:
                d=out/r['id'];z=dict(id=r['id'],split=r['split'])
                try:capture(d,**{k:v for k,v in r.items() if k not in ('id','split')})
                except Exception as e:
                    z.update(status='CAPTURE_OR_REPLAY_FAILED',reason=str(e));fail.append(z);(out/(r['id']+'.error.txt')).write_text(traceback.format_exc())
                else:z.update(status='CAPTURE_REPLAY_PASS');ok[r['split']].append(str(d.resolve()))
                f.write(json.dumps(z)+'\n');f.flush()
    summary=dict(scope='TARGETED_TURN_CONFLICT_REVIEW_NOT_PROVEN_RESPONSE',planned=len(rows),executed=execute,successes=ok,failures=fail,training_allowed=False,formal_sc=False)
    if all(ok.values()):summary['export']=export(ok['training'],ok['validation'],out/'views',retain_footprints=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args();print(json.dumps(run(a.output,a.execute),indent=2))
