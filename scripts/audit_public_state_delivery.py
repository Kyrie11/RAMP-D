#!/usr/bin/env python3
"""Controlled metadata visibility/delay on captured CARLA states. This is not
actual sensor-derived visibility or a measured tracker error distribution."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.public_track_inputs import delivered_track_frames,build_track_inputs
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.datasets.split_manifest import canonical_digest as digest


def run(source,out):
    p=source/'state_logs.json';s=json.loads((source/'summary.json').read_text());d=json.loads(p.read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors']:raise ValueError('source')
    out.mkdir(parents=True,exist_ok=False);rows=[];counts={}
    for mode in ('immediate','delay_0.2','occluded_30_69'):
        cnt=Counter()
        for ep in d['episodes']:
            packets=[]
            for k,f in enumerate(ep['frames']):
                t=f['time_s']
                for a in f['actors']:
                    i=a['id'];hidden=i!='ego' and mode=='occluded_30_69' and 30<=k<70
                    if not hidden:packets.append(dict(source_time_s=t,received_time_s=t+(.2 if mode=='delay_0.2' and i!='ego' else 0.),actor=a,channel='EGO_LOCALIZATION' if i=='ego' else 'DECLARED_VISIBILITY'))
            registry=PublicTrackRegistry()
            for k in range(10,len(ep['frames'])):
                t=ep['frames'][k]['time_s'];public=delivered_track_frames(packets,t,ego_id='ego');X,meta=build_track_inputs(public,'ego',d['map_segments'],mode='TRACKED_PUBLIC',cutoff_time_s=t)
                # Verify exactly the same inputs from packets with no future
                # arrival records at all. This catches arrival/cutoff leakage.
                again=delivered_track_frames([p for p in packets if p['received_time_s']<=t],t,ego_id='ego')
                if digest(again)!=digest(public):raise ValueError('future arrival leak')
                registry.update(packets,t);persistent=next((z for z in registry.snapshot() if z['id']=='target'),None)
                if persistent and persistent['received_time_s']>t:raise ValueError('registry future leakage')
                cnt['persistent_target_retained']+=persistent is not None
                cnt['persistent_outside_model_window']+=persistent is not None and persistent['age_s']>1.00001
                now='target'in meta['actor_ids'];stale=next((z for z in meta['stale_tracks'] if z['id']=='target'),None)
                cnt['queries']+=1;cnt['target_current']+=now;cnt['target_stale_in_window']+=stale is not None;cnt['target_no_current_or_history']+=not now and stale is None
                rows.append(dict(arm=ep['arm'],mode=mode,cutoff=t,public_frame_digest=digest(public),current_target=now,last_measurement=stale,persistent_target=persistent,independent_support_removed=False,scope='DECLARED_PACKET_DELIVERY_NOT_DETECTOR_TRAINING',training_allowed=False,formal_sc=False))
        counts[mode]=dict(cnt)
    (out/'rows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));summary=dict(scope='ACTUAL_STATES_CONTROLLED_PUBLIC_DELIVERY_NOT_SENSOR_LABELS',counts=counts,rows=len(rows),future_arrival_replay_pass=len(rows),formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
