#!/usr/bin/env python3
"""Recompute the receipt's projected tube membership; no physical authorization."""
import argparse,hashlib,json,sys,math
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import box
from rampd_core.certificate import replay_certificate

def run(source):
 p=source/'trace.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text())
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['physical_authorization'] or s['status']!=d['status']:raise ValueError('receipt')
 fs=d['frames'];snap=d['snapshots'];plans={z['offset']:z for z in d['plans']}
 if len(fs)!=len(snap) or any(f['time_s']!=r['time_s'] for f,r in zip(fs,snap)) or any(b['frame']!=a['frame']+1 or abs(b['time_s']-a['time_s']-.1)>1e-5 for a,b in zip(snap,snap[1:])):raise ValueError('clock')
 out=[];axes=('px','py','psi_proxy','v','a_fd','delta_proxy')
 for row in d['trial']:
    k,i=row['offset'],row['sample'];plan=plans[k];c=plan['result']['certificate'];u=plan['result']['control']
    if not replay_certificate(c).ok or list(u)!=row['reference_control']:raise ValueError('certificate identity')
    t=Q(i,10);z=[seg for seg in c['segments'] if Q(*map(int,seg['start_time_exact']))<=t<=Q(*map(int,seg['end_time_exact']))]
    if not z:raise ValueError('uncovered sample')
    # Every covering closed tube must contain the point; checking only the
    # first at a shared boundary can miss an inconsistency.
    pnt=row['observed_projected'];
    # Recover the fixed lane frame from the bound initial receipt and raw
    # initial yaw; then rederive measured coordinates and finite differences.
    root=plans[0];r0=root['declared_proxy_receipt'];clock=root['absolute_mission_start_s'];index=next(j for j,f in enumerate(fs) if f['time_s']==clock);idx=index+10*k+i
    if idx>=len(fs):raise ValueError('sample frame absent')
    get=lambda j:next(z['state'] for z in fs[j]['actors'] if z['id']=='target')
    anchor=get(index);state=get(idx);prev=get(idx-1);h=anchor[2]-r0['measured_yaw_residual'];cx,sy=math.cos(h),math.sin(h);dx,dy=state[0]-anchor[0],state[1]-anchor[1];speed=lambda z:cx*z[3]+sy*z[4];dt_obs=fs[idx]['time_s']-fs[idx-1]['time_s'];measured=[r0['projected_x']+cx*dx+sy*dy,r0['projected_y']-sy*dx+cx*dy,0.,speed(state),(speed(state)-speed(prev))/dt_obs,0.]
    yaw=math.atan2(math.sin(state[2]-h),math.cos(state[2]-h))
    if max(abs(a-b) for a,b in zip(measured,pnt))>1e-7 or abs(yaw-row['measured_yaw_residual'])>1e-7 or abs(fs[idx]['time_s']-clock-k-i/10)>1e-5:raise ValueError('raw projected measurement replay')
    if 'frame' in row and (row['frame']!=snap[idx]['frame'] or row['measurement_time_s']!=fs[idx]['time_s']):raise ValueError('sample binding')
    viol={a: max(max(lo-x,x-hi,0.) for seg in z for lo,hi in [seg['tube'][j]]) for j,(a,x) in enumerate(zip(axes,pnt))}
    ref=box(c['initial']);v=(ref.v.lo+ref.v.hi)/2;acc=(ref.a.lo+ref.a.hi)/2;dt=float(t);target=v+acc*dt+.5*u[0]*dt*dt
    if abs(target-row['desired_speed'])>1e-8:raise ValueError('reference speed')
    # Difference quotient measures average acceleration, not instantaneous state.
    # Bound the reference average via all overlapping validated derivative tubes.
    from rampd_core.interval import Interval
    left=t-Q(1,10);averaged=[Interval(*seg['tube'][4])+Interval(*c['derivative_disturbance'][3]) for seg in c['segments'] if Q(*map(int,seg['start_time_exact']))<t and Q(*map(int,seg['end_time_exact']))>left]
    if not averaged:raise ValueError('average reference interval absent')
    alo,ahi=min(z.lo for z in averaged),max(z.hi for z in averaged)
    out.append(dict(average_acceleration_outer=[alo,ahi],average_acceleration_violation=max(alo-pnt[4],pnt[4]-ahi,0.),reference_average_acceleration=acc+u[0]*(dt-.05),instantaneous_comparison_not_valid_for_fd=True,offset=k,sample=i,covered_segments=len(z),projected_all_tubes=not any(viol.values()),violations=viol,desired_speed=target,actual_speed=pnt[3],speed_error=pnt[3]-target,average_acceleration=pnt[4],reference_instantaneous_acceleration=acc+u[0]*dt,measured_yaw_residual=row['measured_yaw_residual'],physical_authorization=False))
 return dict(scope='PROJECTED_RECEIPT_REPLAY_NOT_CALIBRATION',samples=out,frames=len(fs),status=d['status'],physical_authorization=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.source),indent=2))
