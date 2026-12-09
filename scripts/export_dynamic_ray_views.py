#!/usr/bin/env python3
"""Replay aligned dual-channel scripted-motion CARLA captures. Geometry is offline
metadata. Zero returns do not imply no detection, occlusion or awareness."""
import argparse,json,math,sys,tempfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.public_frame_contract import semantic_ray_hits
from rampd_core.public_lidar_clusters import lidar_cluster_frame

def check(ok,msg):
    if not ok:raise ValueError(msg)
def pose(x):return isinstance(x,dict) and set(x)=={'x','y','z','pitch','yaw','roll'} and all(math.isfinite(v) for v in x.values())
def bbox(b):return isinstance(b,dict) and set(b)=={'center_xyz','extent_xyz','rotation_deg'} and all(len(v)==3 and all(math.isfinite(x) for x in v) for v in b.values()) and min(b['extent_xyz'])>0

def replay(source):
    d=Path(source);s=json.loads((d/'summary.json').read_text());dist=s['target_distances_m'];H=len(dist);p=s['motion_profile']
    check(s['scope']=='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION' and s['status']=='ALIGNED_SCRIPTED_DYNAMIC_RAYS' and s['paired_raw'] is True and not s['cleanup_errors'] and all(s[k] is False for k in ('training_allowed','online_allowed','formal_sc')) and s['fixed_delta_s']==.05 and 2<=H<=20 and p in ('approach','depart'),'dynamic capture scope')
    want=[22.-.3*j for j in (range(H) if p=='approach' else reversed(range(H)))];check(dist==want,'dynamic target schedule')
    family=canonical_digest(dict(map=s['source']['opendrive_sha256'],site=s['site'],profile=p));arms={a:[] for a in ('A','AA','B')};last=-1;counts=Counter();out=[]
    for r in s['rows']:
        m=r['semantic_teacher_measurement'];t=r['offline_teacher'];raw=r['public_raw_measurement'];a=m['arm'];j=m['step'];f=m['frame'];check(a in arms and j==len(arms[a]) and 0<=j<H and f>last and (t['occluder_id'] is not None)==(a=='B'),'dynamic arm/frame identity');last=f
        check(all(pose(t[k]) for k in ('target_pose','ego_pose')) and pose(m['sensor_transform']) and pose(raw['sensor_transform']) and all(bbox(t[k]) for k in ('target_bbox','ego_bbox')) and t['scripted_target_distance_m']==dist[j] and ((bbox(t['occluder_bbox']) and pose(t['occluder_pose'])) if a=='B' else t['occluder_bbox'] is None and t['occluder_pose'] is None),'dynamic geometry metadata')
        check(m.get('file')==f'semantic_{f}.bin' and raw.get('file')==f'raw_{f}.bin','dynamic filenames');ids=[t['target_id']]+([t['occluder_id']] if a=='B' else [])
        sem=semantic_ray_hits(expected_frame=f,expected_time=m['time_s'],frame=m['measured_frame'],timestamp=m['measured_timestamp_s'],raw=(d/m['file']).read_bytes(),actor_ids=ids);check(sem['status']=='ALIGNED_SEMANTIC_RAYS' and all(m.get(k)==v for k,v in sem.items()),'dynamic semantic replay')
        rr=lidar_cluster_frame((d/raw['file']).read_bytes(),frame=raw['measured_frame'],timestamp=raw['measured_timestamp_s'],expected_frame=f,expected_time=m['time_s']);check(rr['status']=='ALIGNED_RAW_MEASUREMENT','dynamic raw clock')
        for k,v in rr.items():
            if k=='clusters':
                old=raw.get(k);check(isinstance(old,list) and len(old)==len(v),'dynamic cluster count')
                for x,y in zip(old,v):check(x['point_indices']==y['point_indices'] and x['point_count']==y['point_count'] and x['sample_aabb']==y['sample_aabb'] and np.allclose(x['sample_centroid'],y['sample_centroid'],rtol=0,atol=1e-5),'dynamic cluster replay')
            else:check(raw.get(k)==v,'dynamic raw replay')
        if j:check(abs(m['time_s']-arms[a][-1]['time_s']-.05)<1e-5,'dynamic clock step')
        z=dict(family=family,profile=p,arm=a,step=j,frame=f,time_s=m['time_s'],semantic_sha256=sem['sha256'],raw_sha256=rr['measurement_sha256'],raw_point_count=rr['point_count'],target_hit_count=sem['hit_counts'][str(ids[0])],target_positive_hit=sem['ray_hit'][str(ids[0])],sensor_transform=m['sensor_transform'],raw_sensor_transform=raw['sensor_transform'],offline_geometry=t,detection=None,occlusion=None,free_space=None,awareness=None,scope='SCRIPTED_DYNAMIC_SAMPLE_RETURN_AND_OFFLINE_GEOMETRY_ONLY',training_allowed=False,online_allowed=False,formal_sc=False);z['digest']=canonical_digest(z);arms[a].append(z);out.append(z);counts['frames']+=1;counts['raw_points']+=rr['point_count'];counts[a+':hit_positive']+=bool(z['target_hit_count']);counts[a+':zero_returns']+=not z['target_hit_count']
    check(all(len(v)==H for v in arms.values()),'dynamic roster incomplete')
    for j in range(H):
        ref=arms['A'][j]
        for a in ('AA','B'):
            x=arms[a][j];check(all(x['offline_geometry'][k]==ref['offline_geometry'][k] for k in ('target_id','target_pose','ego_pose','target_bbox','ego_bbox','scripted_target_distance_m')) and all(x[k]==ref[k] for k in ('sensor_transform','raw_sensor_transform')),'dynamic paired pose mismatch')
        counts['AA_semantic_byte_matches']+=ref['semantic_sha256']==arms['AA'][j]['semantic_sha256']
    check(arms['A'][0]['offline_geometry']['target_pose']!=arms['A'][-1]['offline_geometry']['target_pose'],'dynamic target did not move')
    return out,dict(counts),family

def run(sources,out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() or not sources:raise ValueError('dynamic source roster/output')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));families=set();counts=Counter();receipts=[]
    try:
        with (tmp/'rows.jsonl').open('x') as f:
            for d in sources:
                rr,c,family=replay(d);check(family not in families,'duplicate dynamic geometry/profile');families.add(family);counts.update(c);receipts.append(dict(path=str(Path(d).resolve()),summary_sha256=file_sha(Path(d)/'summary.json'),family=family))
                for r in rr:f.write(json.dumps(r,allow_nan=False)+'\n')
        s=dict(scope='DYNAMIC_SCRIPTED_SENSOR_EVIDENCE_REVIEW_ONLY',source_roster=receipts,geometry_profile_families=len(families),counts=dict(counts),files={'rows.jsonl':file_sha(tmp/'rows.jsonl')},detection_labels=0,occlusion_labels=0,free_space_labels=0,awareness_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(s,indent=2));tmp.rename(out);return s
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
