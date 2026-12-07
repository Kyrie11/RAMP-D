#!/usr/bin/env python3
"""Compare CARLA snapshot acceleration with FD, and reference displacement.
Empirical sampled diagnostics only; no inferred continuous uncertainty bound.
"""
import argparse,json,math,sys
from pathlib import Path
from audit_ackermann_calibration import run as audit

def run(sources):
    rows=[]
    for p in sources:
        a=audit(p);d=json.loads((p/'trace.json').read_text());n=len(d['frames'])-len(d['calibration']);lane=next(z for z in d['map_segments'] if z['kind']=='lane');dx,dy=[lane['end'][i]-lane['start'][i] for i in range(2)];length=math.hypot(dx,dy);ux,uy=dx/length,dy/length
        x0=d['calibration'][0]['before']['projected_x'];v=d['calibration'][0]['before']['speed_mps'];ref=x0;samples=[]
        for j,r in enumerate(d['calibration']):
            b=r['before'];q=r['after'];dt=q['dt_s'];u=r['desired_speed'];ref+=(v+u)*dt/2;v=u
            a_world=next(x for x in d['snapshots'][n+j]['offline_geometry'] if x['id']=='target')['acceleration_world'];inst=ux*a_world[0]+uy*a_world[1]
            samples.append(dict(sample=j+1,reference_position=ref,position_error_m=q['projected_x']-ref,speed_error_mps=q['speed_mps']-u,fd_accel_mps2=q['acceleration_fd_mps2'],snapshot_projected_accel_mps2=inst,fd_minus_snapshot_accel_mps2=q['acceleration_fd_mps2']-inst,lateral_m=q['lateral_m'],yaw_rad=q['yaw_rad']))
        rows.append(dict(profile=a['profile'],trace_sha256=a['source_sha256'],samples=samples,max_abs={k:max(abs(x[k]) for x in samples) for k in ('position_error_m','speed_error_mps','fd_minus_snapshot_accel_mps2','lateral_m','yaw_rad')}))
    return dict(scope='EMPIRICAL_SAMPLED_STATE_RESIDUAL_NOT_BOUND',profiles=rows,physical_authorization=False,training_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.sources);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print([(x['profile'],x['max_abs']) for x in r['profiles']])
