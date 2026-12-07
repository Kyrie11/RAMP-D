#!/usr/bin/env python3
"""Recompute the receipt's projected tube membership; no physical authorization."""
import argparse,hashlib,json,sys,math
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from straight_shadow_anchor import anchor_diagnostics,warmup_decision,warmup_config
from actuator_readiness import drive_initialization,warmup_readback,forward_gear_ready

def run(source):
 p=source/'trace.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text())
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['physical_authorization'] or s['status']!=d['status']:raise ValueError('receipt')
 fs=d['frames'];snap=d['snapshots'];plans={z['offset']:z for z in d['plans']}
 if len(fs)!=len(snap) or any(f['time_s']!=r['time_s'] for f,r in zip(fs,snap)) or any(b['frame']!=a['frame']+1 or abs(b['time_s']-a['time_s']-.1)>1e-5 for a,b in zip(snap,snap[1:])):raise ValueError('clock')
 # New receipts bind the exact lane frame, resource polygons, and causal warmup decisions.
 # Legacy failed receipts retain raw frames and the selected waypoint, but not the
 # exact post-selection projection. Reconstruct that frame as a diagnostic only.
 warm=None
 if 'warmup_config' in d:
    cfg=d['warmup_config'];expected=warmup_config(settle=cfg['mode']=='BOUNDED_SETTLE',max_ticks=cfg['max_ticks'] if cfg['mode']=='BOUNDED_SETTLE' else 80,spawn_distance=cfg['spawn_distance_m'],target_speed=cfg['target_speed_mps'])
    if cfg!=expected:raise ValueError('warmup configuration')
    rows=d['warmup'];n=len(rows)
    if n>len(fs) or n>cfg['max_ticks']:raise ValueError('warmup length')
    for j,row in enumerate(rows,1):
        replay=dict(tick=j,frame=snap[j-1]['frame'],**warmup_decision(fs[:j],d['map_segments'],d['resource_polygons'],cfg))
        if row!=replay or (j<n and row['decision']!='CONTINUE'):raise ValueError('warmup decision replay')
    final=rows[-1] if rows else None
    if s.get('warmup_final')!=final or s.get('warmup_ticks')!=n:raise ValueError('warmup summary binding')
    if d['status'].startswith('WARMUP_') and (not final or final['decision']!=d['status'] or plans or d['trial'] or n!=len(fs)):raise ValueError('warmup rejection binding')
    if plans and (not final or final['decision']!='READY' or plans[0]['absolute_mission_start_s']!=fs[n-1]['time_s']):raise ValueError('mission anchor binding')
    warm=dict(scope='RAW_PREFIX_DECISION_REPLAY',config=cfg,ticks=n,final=final,rows=rows)
 elif len(fs)>=2:
    n=next((j+1 for j,f in enumerate(fs) if plans and f['time_s']==plans[0]['absolute_mission_start_s']),len(fs))
    waypoint=d.get('site',{}).get('chosen_waypoint')
    if waypoint and n>=2:
        h=-math.radians(waypoint['yaw_deg']);o=[waypoint['x_m'],-waypoint['y_m']];c,si=math.cos(h),math.sin(h)
        point=lambda x,y:[o[0]+c*x-si*y,o[1]+si*x+c*y]
        maps=[dict(kind='lane',start=o,end=point(80,0))];polys={r:[point(x,y) for x,y in [(lo,-1.8),(hi,-1.8),(hi,1.8),(lo,1.8)]] for r,lo,hi in [('r1',24.,27.),('r2',30.,34.)]}
        warm=dict(scope='LEGACY_CHOSEN_WAYPOINT_RECONSTRUCTION_NOT_EXACT_FRAME_BINDING',ticks=n,final=anchor_diagnostics(fs[:n],maps,polys))
 init=d.get('drive_init')
 if init is not None:
    fs0,sn0=init['frames'],init['snapshots'];records=init['records']
    if len(fs0)!=len(sn0) or len(records)!=len(sn0) or any(f['time_s']!=r['time_s'] for f,r in zip(fs0,sn0)) or any(b['frame']!=a['frame']+1 or abs(b['time_s']-a['time_s']-.1)>1e-5 for a,b in zip(sn0,sn0[1:]+snap[:1])):raise ValueError('drive initialization clock')
    it=iter(sn0)
    def step(cmd):
        r=next(it)
        if r['command']!={'drive_init':cmd}:raise ValueError('drive initialization command')
        return r['control_readback']
    try: replay=drive_initialization(step)
    except StopIteration as e:raise ValueError('truncated drive initialization') from e
    if next(it,None) is not None or replay!={k:init[k] for k in ('status','records')} or s.get('drive_init_status')!=init['status']:raise ValueError('drive initialization replay')
    if init['status']!='DRIVE_READY' and (fs or plans or d['trial'] or d['status']!=init['status']):raise ValueError('drive initialization rejection binding')
    if d['status']=='DRIVE_GEAR_LOST' and (not snap or forward_gear_ready(snap[-1]['control_readback']) or plans or d['trial']):raise ValueError('gear rejection binding')
 readback=warmup_readback(fs,snap,n=warm['ticks'] if warm else len(fs))
 if 'warmup_readback' in s and s['warmup_readback']!=readback:raise ValueError('warmup readback binding')
 out=[];axes=('px','py','psi_proxy','v','a_fd','delta_proxy')
 if d['trial']:
    from rampd_core.curved_branch_reference import box
    from rampd_core.certificate import replay_certificate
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
    ref=box(c['initial']);v=(ref.v.lo+ref.v.hi)/2;acc=(ref.a.lo+ref.a.hi)/2
    if k:
        last=next((r for r in d['trial'] if r['offset']==k-1 and r['sample']==10),None)
        if last is None or not ref.contains(last['observed_projected']):raise ValueError('prior projected endpoint absent')
        v,acc=last['observed_projected'][3:5]
    dt=float(t);target=v+acc*dt+.5*u[0]*dt*dt
    if abs(target-row['desired_speed'])>1e-8:raise ValueError('reference speed')
    # Difference quotient measures average acceleration, not instantaneous state.
    # Bound the reference average via all overlapping validated derivative tubes.
    from rampd_core.interval import Interval
    left=t-Q(1,10);averaged=[Interval(*seg['tube'][4])+Interval(*c['derivative_disturbance'][3]) for seg in c['segments'] if Q(*map(int,seg['start_time_exact']))<t and Q(*map(int,seg['end_time_exact']))>left]
    if not averaged:raise ValueError('average reference interval absent')
    alo,ahi=min(z.lo for z in averaged),max(z.hi for z in averaged)
    out.append(dict(average_acceleration_outer=[alo,ahi],average_acceleration_violation=max(alo-pnt[4],pnt[4]-ahi,0.),reference_average_acceleration=acc+u[0]*(dt-.05),instantaneous_comparison_not_valid_for_fd=True,offset=k,sample=i,covered_segments=len(z),projected_all_tubes=not any(viol.values()),violations=viol,desired_speed=target,actual_speed=pnt[3],speed_error=pnt[3]-target,average_acceleration=pnt[4],reference_instantaneous_acceleration=acc+u[0]*dt,measured_yaw_residual=row['measured_yaw_residual'],physical_authorization=False))
 return dict(scope='PROJECTED_RECEIPT_REPLAY_NOT_CALIBRATION',samples=out,frames=len(fs),status=d['status'],warmup=warm,warmup_readback=readback,drive_init_status=init['status'] if init else None,plans=len(plans),actuator_samples=len(out),conformance_evaluated=bool(out),physical_authorization=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.source),indent=2))
