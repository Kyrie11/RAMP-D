#!/usr/bin/env python3
"""Re-review all positive brake inputs, no actuator or friction identification."""
import argparse,hashlib,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.a65_carla_conformance import audit_brake_conformance

def run(a):
    rows=[]
    for f in sorted(a.source.glob('carla_brake_*.json')):
        d=json.loads(f.read_text());t=d['trials'][0];r=audit_brake_conformance(d);s=t['samples'];post=[x for x in s if x['frame']>t['trigger_frame']];ref=next(x for x in s if x['frame']==t['trigger_frame']);assert post
        dt=statistics.median(b['sim_time_s']-c['sim_time_s'] for c,b in zip(post,post[1:]));brake=post[0]['command_brake'];
        if any(abs(x['command_brake']-brake)>1e-6 or abs(x['actual_brake']-brake)>1e-6 for x in post):raise ValueError('brake input changed')
        rows.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),dt=round(dt,5),brake=round(brake,3),trigger_speed=ref['planar_speed_mps'],final_speed=post[-1]['planar_speed_mps'],max_sensor_decel=r['max_reported_deceleration_mps2'],max_fd_decel=r['max_speed_difference_deceleration_mps2'],reasons=r['reasons'],stopped_displacement=r.get('sampled_trigger_to_near_stop_displacement_m')))
    if not rows:raise ValueError('no source traces')
    groups=[]
    for dt,brake in sorted({(r['dt'],r['brake']) for r in rows}):
        rs=[r for r in rows if (r['dt'],r['brake'])==(dt,brake)];groups.append(dict(dt=dt,brake=brake,repeats=len(rs),mean_peak_fd=statistics.mean(r['max_fd_decel'] for r in rs),mean_final_speed=statistics.mean(r['final_speed'] for r in rs),repeat_peak_spread=max(r['max_fd_decel'] for r in rs)-min(r['max_fd_decel'] for r in rs),mean_trigger_speed=statistics.mean(r['trigger_speed'] for r in rs),reason_sets=[r['reasons'] for r in rs]))
    out=dict(scope='DESCRIPTIVE_BRAKE_INPUT_TIMESTEP_REVIEW_NOT_CALIBRATION',rows=rows,groups=groups,actuator_calibrated=False,formal_sc=False,training_allowed=False,online_allowed=False);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(groups,indent=2));return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
