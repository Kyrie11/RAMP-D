#!/usr/bin/env python3
"""Replay short isolated Ackermann command profiles, empirical only."""
import argparse,hashlib,json,math
from pathlib import Path
from actuator_readiness import calibration_targets,forward_gear_ready
from straight_shadow_anchor import anchor_diagnostics
from audit_actuator_conformance import run as audit_warmup


def run(source):
    # Reuse independent warmup/receipt replay. No native certificate is needed.
    r=audit_warmup(source);d=json.loads((source/'trace.json').read_text());s=json.loads((source/'summary.json').read_text());profile=d['calibration_profile'];rows=d['calibration'];n=s['warmup_ticks']
    if d['plans'] or d['trial'] or r['actuator_samples'] or s['calibration_samples']!=len(rows) or len(d['frames'])!=n+len(rows) or not r['warmup']['final']['decision']=='READY':raise ValueError('calibration binding')
    f=d['frames'];maps=d['map_segments'];polys=d['resource_polygons'];snap=d['snapshots'];anchor=anchor_diagnostics(f[:n],maps,polys);v0=anchor['speed_mps'];config=d.get('calibration_config') or dict(ticks=4,rate_mps2=.25);targets=calibration_targets(v0,profile,ticks=config['ticks'],rate=config['rate_mps2']);errors=[];previous=v0
    for i,row in enumerate(rows):
        j=n+i;before=anchor_diagnostics(f[:j],maps,polys);after=anchor_diagnostics(f[:j+1],maps,polys);target=targets[i];cmd=snap[j]['command']['ackermann'];readback=snap[j]['control_readback']
        if row!=dict(sample=i+1,frame=snap[j]['frame'],desired_speed=target,before=before,after=after,readback=readback,physical_authorization=False) or cmd['speed']!=target or before['resource_headroom_m']<=.9 or not before['eligible']:raise ValueError('calibration sample binding')
        err=after['speed_mps']-target;reference_average=(target-previous)/after['dt_s'];errors.append(dict(sample=i+1,speed_error_mps=err,average_acceleration_error_mps2=after['acceleration_fd_mps2']-reference_average,projected_x=after['projected_x'],yaw=after['yaw_rad'],readback=readback));previous=target
    if (s['status']=='CALIBRATION_SAMPLES_RECORDED_NOT_BOUND')!=(len(rows)==len(targets) and bool(rows) and rows[-1]['after']['eligible'] and forward_gear_ready(rows[-1]['readback'])):raise ValueError('calibration completion')
    return dict(scope='EMPIRICAL_COMMAND_PROFILE_NOT_DISTURBANCE_BOUND',profile=profile,status=s['status'],samples=errors,source_sha256=s['sha256'],max_abs_speed_error_mps=max((abs(x['speed_error_mps']) for x in errors),default=None),max_abs_average_acceleration_error_mps2=max((abs(x['average_acceleration_error_mps2']) for x in errors),default=None),physical_authorization=False,training_allowed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print(r)
