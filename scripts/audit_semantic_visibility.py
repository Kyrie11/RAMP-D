#!/usr/bin/env python3
"""Replay raw semantic measurements; IDs/poses are offline targets, never public inputs."""
import argparse,json,hashlib,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.public_frame_contract import semantic_ray_hits
from rampd_core.public_lidar_clusters import lidar_cluster_frame
import numpy as np
from rampd_core.datasets.split_manifest import canonical_digest

def audit(source,output):
    s=json.loads((source/'summary.json').read_text());rows=[];arms={a:[] for a in ('A','AA','B')};seen=set();last=-1;raw_aligned=0;raw_points=0;raw_hashes={a:set() for a in arms}
    if s['scope']!='STATIC_SEMANTIC_RAY_TEACHER_NOT_DETECTION' or s['cleanup_errors'] or any(s[k] is not False for k in ('formal_sc','training_allowed','online_allowed')):raise ValueError('semantic receipt scope')
    for r in s['rows']:
        m=r['semantic_teacher_measurement'];t=r['offline_teacher'];ids=[t['target_id']]+([t['occluder_id']] if t['occluder_id'] is not None else [])
        arm=m['arm'];step=m['step'];name=m.get('file');frame=m['frame']
        if arm not in arms or step!=len(arms[arm]) or frame<=last or (arm,step) in seen or (arm=='B')!=(len(ids)==2):raise ValueError('arm/clock identity')
        seen.add((arm,step));last=frame
        if name is not None and name!=f'semantic_{frame}.bin':raise ValueError('raw filename')
        raw=(source/name).read_bytes() if name else None
        got=semantic_ray_hits(expected_frame=frame,expected_time=m['time_s'],frame=m['measured_frame'],timestamp=m['measured_timestamp_s'],raw=raw,actor_ids=ids)
        if any(m.get(k)!=v for k,v in got.items()):raise ValueError('semantic raw replay disagreement')
        # Independently replay the public XYZI stream when collected. Do not use
        # semantic actor IDs to construct detector or free-space targets.
        if s.get('paired_raw'):
            mraw=r.get('public_raw_measurement')
            if not isinstance(mraw,dict) or mraw.get('file')!=f'raw_{frame}.bin':raise ValueError('paired raw filename/frame')
            gotraw=lidar_cluster_frame((source/mraw['file']).read_bytes(),frame=mraw['measured_frame'],timestamp=mraw['measured_timestamp_s'],expected_frame=frame,expected_time=m['time_s'])
            if gotraw['status']!='ALIGNED_RAW_MEASUREMENT':raise ValueError('paired raw clock')
            for k,v in gotraw.items():
                if k=='clusters':
                    old=mraw.get(k)
                    if not isinstance(old,list) or len(old)!=len(v):raise ValueError('raw cluster count')
                    for a,b in zip(old,v):
                        if a['point_indices']!=b['point_indices'] or a['point_count']!=b['point_count'] or not np.allclose(a['sample_centroid'],b['sample_centroid'],rtol=0,atol=1e-5) or a['sample_aabb']!=b['sample_aabb']:raise ValueError('raw cluster replay disagreement')
                elif mraw.get(k)!=v:raise ValueError('raw measurement replay disagreement: '+k)
            raw_aligned+=1;raw_points+=gotraw['point_count'];raw_hashes[arm].add(gotraw['measurement_sha256'])
        # An aligned complete sensor output permits an exact sampled hit-count
        # target, including 0; this is not a detection/visibility negative.
        out=dict(arm=arm,step=step,frame=frame,time_s=m['time_s'],family='carla_static:'+s['source']['opendrive_sha256'],target_hit_count=got['hit_counts'][str(ids[0])],target_positive_hit=got['ray_hit'][str(ids[0])],blocker_hit_count=got['hit_counts'].get(str(ids[-1])) if len(ids)==2 else None,raw_sha256=got['sha256'],scope='SAMPLED_SEMANTIC_RETURN_COUNT_ONLY',detection=None,occlusion=None,free_space=None,training_allowed=False,online_allowed=False,formal_sc=False);out['digest']=canonical_digest(out);rows.append(out);arms[arm].append((r,out))
    if not arms['A'] or len({len(v) for v in arms.values()})!=1:raise ValueError('incomplete A/AA/B')
    for arm in arms:
        for r,o in arms[arm]:
            ref=arms['A'][0][0];t=r['offline_teacher'];q=ref['offline_teacher']
            if any(t[k]!=q[k] for k in ('target_id','target_pose','ego_pose')) or r['semantic_teacher_measurement']['sensor_transform']!=ref['semantic_teacher_measurement']['sensor_transform']:raise ValueError('static pose mismatch')
    repeats=sum(x[1]['raw_sha256']==y[1]['raw_sha256'] and x[1]['raw_sha256'] is not None for x,y in zip(arms['A'],arms['AA']))
    result=dict(scope='STATIC_SEMANTIC_RECEIPT_REVIEW',frames=len(rows),aligned=sum(r['target_hit_count'] is not None for r in rows),AA_byte_matches=repeats,arm_counts={a:dict(frames=len(v),target_hits=sum(x[1]['target_hit_count'] or 0 for x in v),positive_frames=sum(x[1]['target_positive_hit'] is True for x in v),zero_return_frames=sum(x[1]['target_hit_count']==0 for x in v),blocker_hits=sum(x[1]['blocker_hit_count'] or 0 for x in v),unique_raw_hashes=len({x[1]['raw_sha256'] for x in v})) for a,v in arms.items()},independent_families=1,raw_aligned=raw_aligned,raw_points=raw_points,raw_unique_hashes_by_arm={a:len(v) for a,v in raw_hashes.items()},detection_labels=0,free_space_labels=0,occlusion_labels=0,source_sha256=hashlib.sha256((source/'summary.json').read_bytes()).hexdigest(),training_allowed=False,formal_sc=False,online_allowed=False)
    output.mkdir(parents=True,exist_ok=False);p=output/'rows.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows));result['rows_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();(output/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(audit(a.source,a.output))
