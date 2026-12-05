#!/usr/bin/env python3
"""Independent mechanism coverage; a named arm is not a covered phenomenon."""
import argparse,json,math,hashlib
from pathlib import Path

def run(source,audit):
 p=source/'state_logs.json';d=json.loads(p.read_text());s=json.loads((source/'summary.json').read_text());g=json.loads(audit.read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256'] and not d['cleanup_errors']
 if g.get('source_sha256') not in (None,s['sha256']):raise ValueError('geometry audit source mismatch')
 rows=[]
 for e in d['episodes']:
  z=[next(a['state'] for a in f['actors'] if a['id']=='target') for f in e['frames']];v=[x[3]*math.cos(x[2])+x[4]*math.sin(x[2]) for x in z];yaw=sum(abs(math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2]))) for a,b in zip(z,z[1:]));rr=[r for r in g['rows'] if r['arm']==e['arm'] and r['actor']=='target'];cs=[r['contact'] for r in rr];assert all(len(x)==len(z) for x in cs)
  rev=sum(x<-.05 for x in v);reentry=sum(r['reentry_allowed']==[True] for r in rr);occup_stop=sum(abs(v[k])<.1 and any(x[k] for x in cs) for k in range(len(z)));readback=[r.get('control_readback') for r in e['offline_records']];ack=[r.get('requested_ackermann') for r in e['offline_records']];ae=[abs(v[k]-u['speed']) for k,u in enumerate(ack) if u is not None]
  rows.append(dict(arm=e['arm'],min_signed_speed=min(v),max_signed_speed=max(v),reverse_samples=rev,heading_total_variation_rad=yaw,resource_reentry_rows=reentry,occupied_near_stop_samples=occup_stop,readback_samples=sum(x is not None for x in readback),reverse_gear_samples=sum(x is not None and x['gear']<0 for x in readback),ackermann_samples=len(ae),ackermann_speed_target_mae=sum(ae)/len(ae) if ae else None,actual_physical_reverse_reentry=(rev>0 and reentry>0 and d['scope']=='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION')))
 return dict(scope=d['scope'],source_sha256=s['sha256'],arms=rows,physical_authorization=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--geometry-audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.source,a.geometry_audit),indent=2))
