#!/usr/bin/env python3
"""Sampled command/state response evidence; empirical envelopes are not bounds."""
import argparse,json,hashlib,math,statistics
from pathlib import Path

def run(source):
 p=source/'state_logs.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text())
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['scope']!='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION':raise ValueError('physical receipt required')
 rows=[];arms={}
 for ep in d['episodes']:
    fs=ep['frames'];rec=ep['offline_records'];z=[]
    if len(fs)!=len(rec):raise ValueError('clock roster')
    for j in range(1,len(fs)):
        x,y=(next(a['state'] for a in fs[k]['actors'] if a['id']=='target') for k in (j-1,j));dt=fs[j]['time_s']-fs[j-1]['time_s']
        if abs(dt-.1)>1e-5 or rec[j]['frame']!=rec[j-1]['frame']+1 or rec[j]['time_s']!=fs[j]['time_s']:raise ValueError('clock')
        u=rec[j]['applied_target_command'];h=x[2];h1=y[2];v=x[3]*math.cos(h)+x[4]*math.sin(h);v1=y[3]*math.cos(h1)+y[4]*math.sin(h1);a=(v1-v)/dt;rate=math.atan2(math.sin(h1-h),math.cos(h1-h))/dt
        raw=rec[j].get('target_acceleration_world');raw_a=None if raw is None else raw[0]*math.cos(h1)+raw[1]*math.sin(h1)
        row=dict(arm=ep['arm'],frame=rec[j]['frame'],start=fs[j-1]['time_s'],end=fs[j]['time_s'],control=u,v_before=v,v_after=v1,fd_acceleration=a,fd_heading_rate=rate,reported_longitudinal_acceleration=raw_a,observed_center_delta=[y[0]-x[0],y[1]-x[1]],training_allowed=False,physical_authorization=False);z.append(row);rows.append(row)
    arms[ep['arm']]=dict(samples=len(z),max_abs_fd_acceleration=max(abs(r['fd_acceleration']) for r in z),max_abs_fd_heading_rate=max(abs(r['fd_heading_rate']) for r in z),reverse_speed_samples=sum(r['v_after']<-.05 for r in z),reported_acceleration_samples=sum(r['reported_longitudinal_acceleration'] is not None for r in z),max_abs_reported_vs_fd_acceleration=max((abs(r['fd_acceleration']-r['reported_longitudinal_acceleration']) for r in z if r['reported_longitudinal_acceleration'] is not None),default=None))
 repeat=None
 if 'pulse_A' in arms and 'pulse_AA' in arms:
    a,b=([r for r in rows if r['arm']==arm] for arm in ('pulse_A','pulse_AA'))
    if len(a)==len(b) and all(x['control']==y['control'] for x,y in zip(a,b)):
        repeat=dict(samples=len(a),max_speed_difference=max(abs(x['v_after']-y['v_after']) for x,y in zip(a,b)),max_fd_acceleration_difference=max(abs(x['fd_acceleration']-y['fd_acceleration']) for x,y in zip(a,b)))
 return rows,dict(scope='SAMPLED_EMPIRICAL_ACTUATOR_RESPONSE_NOT_CERTIFIED_RESIDUAL_BOUND',arms=arms,repeat=repeat,rows=len(rows),source_sha256=s['sha256'],physical_authorization=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows,s=run(a.source);a.output.mkdir(parents=True,exist_ok=False);(a.output/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));(a.output/'summary.json').write_text(json.dumps(s,indent=2));print(s)
