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

CAPTURE_CONTRACT='BATCH_TRANSFORM_FIXED_TWO_TICKS_SNAPSHOT_V1'
POSE_TOL_M=1e-4
POSE_TOL_DEG=1e-4

def pose_error(a,b):
    return (math.dist([a[k] for k in ('x','y','z')],[b[k] for k in ('x','y','z')]),max(abs((a[k]-b[k]+180.)%360.-180.) for k in ('pitch','yaw','roll')))

def pose_close(a,b):
    d,r=pose_error(a,b);return d<=POSE_TOL_M and r<=POSE_TOL_DEG

def replay(source, *, raw_only=False):
    d=Path(source);s=json.loads((d/'summary.json').read_text());dist=s['target_distances_m'];H=len(dist);p=s['motion_profile']
    check(s['scope']=='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION' and s['status']=='ALIGNED_SCRIPTED_DYNAMIC_RAYS' and s['paired_raw'] is True and not s['cleanup_errors'] and all(s[k] is False for k in ('training_allowed','online_allowed','formal_sc')) and s['fixed_delta_s']==.05 and 2<=H<=20 and p in ('approach','depart'),'dynamic capture scope')
    want=[22.-.3*j for j in (range(H) if p=='approach' else reversed(range(H)))];check(dist==want,'dynamic target schedule')
    contract=s.get('capture_contract');snapshot_bound=contract==CAPTURE_CONTRACT
    check(contract is None or snapshot_bound,'unknown dynamic capture contract')
    sample_dt=s.get('sample_delta_s',.05)
    check(sample_dt==(.1 if snapshot_bound else .05),'dynamic sample clock contract')
    # Separate the physical site from the profile; approach/depart at the same site
    # are not independent geometry families for a held-out split.
    site=s['site'].get('chosen_start_projection_audit',{}).get('source_pose_xyz_m')
    site_family=canonical_digest(dict(map=s['source']['opendrive_sha256'],site=site if site is not None else s['site']))
    condition=dict(blocker_distance_m=s.get('blocker_distance_m',9.),blocker_offset_m=s.get('blocker_offset_m',0.))
    check(all(math.isfinite(v) for v in condition.values()) and 7<=condition['blocker_distance_m']<=11 and abs(condition['blocker_offset_m'])<=2.5,'dynamic blocker configuration')
    # Condition variants are repeated views of the same site, not new independent sites.
    extra=condition if condition!=dict(blocker_distance_m=9.,blocker_offset_m=0.) else {}
    extended=s.get('capture_geometry_version')=='EXPLICIT_SITE_AND_BLOCKER_V1'
    if extended:
        check(snapshot_bound and 'chosen_waypoint' in s['site'],'explicit capture site binding')
    binding=s.get('site_survey_binding')
    if binding is not None:
        check(isinstance(binding,dict) and binding.get('contract')=='RAY_SITE_PREFLIGHT_V2' and extended and snapshot_bound,'survey binding scope')
        digest=binding.get('survey_sha256');map_digest=s['source'].get('opendrive_sha256')
        check(all(isinstance(x,str) and len(x)==64 and all(k in '0123456789abcdef' for k in x) for x in (digest,map_digest)),'survey/map digest')
        check(isinstance(binding.get('server_version'),str) and binding['server_version'].startswith('0.9.16'),'survey server version')
        check(type(binding.get('spawn_index')) is int and binding['spawn_index']==s['site']['chosen_waypoint']['index'] and s['site']['chosen_waypoint']['source']=='spawn','survey spawn identity')
        plan=binding['plan'];check(pose(plan['ego_spawn_pose']) and pose(plan['blocker_pose']) and len(plan['target_poses'])==H and all(pose(x) for x in plan['target_poses']),'survey geometry plan')
        check(site is not None and len(site)==3 and math.dist(site,[plan['ego_spawn_pose'][k] for k in ('x','y','z')])<=POSE_TOL_M,'survey site anchor')
    family=canonical_digest(dict(site=site_family,profile=p,**extra));arms={a:[] for a in ('A','AA','B')};last=-1;last_time=None;counts=Counter();out=[]
    for r in s['rows']:
        m=r['semantic_teacher_measurement'];t=r['offline_teacher'];raw=r['public_raw_measurement'];a=m['arm'];j=m['step'];f=m['frame'];check(a in arms and j==len(arms[a]) and 0<=j<H and f>last and (t['occluder_id'] is not None)==(a=='B'),'dynamic arm/frame identity')
        if binding is not None and last>=0:
            check(f-last==(2 if j else 3) and abs(m['time_s']-last_time-(f-last)*.05)<1e-5,'survey-bound global tick schedule')
        last=f;last_time=m['time_s']
        check(all(pose(t[k]) for k in ('target_pose','ego_pose')) and pose(m['sensor_transform']) and pose(raw['sensor_transform']) and all(bbox(t[k]) for k in ('target_bbox','ego_bbox')) and t['scripted_target_distance_m']==dist[j] and ((bbox(t['occluder_bbox']) and pose(t['occluder_pose'])) if a=='B' else t['occluder_bbox'] is None and t['occluder_pose'] is None),'dynamic geometry metadata')
        check(m.get('file')==f'semantic_{f}.bin' and raw.get('file')==f'raw_{f}.bin','dynamic filenames');ids=[t['target_id']]+([t['occluder_id']] if a=='B' else [])
        sem=semantic_ray_hits(expected_frame=f,expected_time=m['time_s'],frame=m['measured_frame'],timestamp=m['measured_timestamp_s'],raw=(d/m['file']).read_bytes(),actor_ids=ids);check(sem['status']=='ALIGNED_SEMANTIC_RAYS' and all(m.get(k)==v for k,v in sem.items()),'dynamic semantic replay')
        rr=lidar_cluster_frame((d/raw['file']).read_bytes(),frame=raw['measured_frame'],timestamp=raw['measured_timestamp_s'],expected_frame=f,expected_time=m['time_s']);check(rr['status']=='ALIGNED_RAW_MEASUREMENT','dynamic raw clock')
        for k,v in rr.items():
            if k=='clusters':
                old=raw.get(k);check(isinstance(old,list) and len(old)==len(v),'dynamic cluster count')
                for x,y in zip(old,v):check(x['point_indices']==y['point_indices'] and x['point_count']==y['point_count'] and x['sample_aabb']==y['sample_aabb'] and np.allclose(x['sample_centroid'],y['sample_centroid'],rtol=0,atol=1e-5),'dynamic cluster replay')
            else:check(raw.get(k)==v,'dynamic raw replay')
        if snapshot_bound:
            check(t.get('snapshot_frame')==f and pose(t.get('commanded_target_pose')) and pose_close(t['target_pose'],t['commanded_target_pose']),'dynamic snapshot/command mismatch')
            check(pose(t.get('semantic_snapshot_pose')) and pose(t.get('raw_snapshot_pose')) and pose_close(m['sensor_transform'],t['semantic_snapshot_pose']) and pose_close(raw['sensor_transform'],t['raw_snapshot_pose']),'dynamic sensor snapshot mismatch')
        if extended:
            check((pose(t.get('commanded_blocker_pose')) and pose_close(t['occluder_pose'],t['commanded_blocker_pose'])) if a=='B' else t.get('commanded_blocker_pose') is None,'explicit blocker snapshot')
        if binding is not None:
            check(pose_close(t['ego_pose'],plan['ego_spawn_pose']) and pose_close(t['commanded_target_pose'],plan['target_poses'][j]),'survey-bound ego/target pose mismatch')
            if a=='B':check(pose_close(t['commanded_blocker_pose'],plan['blocker_pose']),'survey-bound blocker pose mismatch')
        if j:
            check(abs(m['time_s']-arms[a][-1]['time_s']-sample_dt)<1e-5,'dynamic clock step')
            if snapshot_bound:check(f-arms[a][-1]['frame']==2,'dynamic sample frame step')
        z=dict(family=family,site_family=site_family,profile=p,**extra,**(dict(road_group=canonical_digest(dict(map=s['source']['opendrive_sha256'],road=s['site']['chosen_waypoint']['road_id']))) if extended else {}),arm=a,step=j,frame=f,time_s=m['time_s'],semantic_sha256=sem['sha256'],raw_sha256=rr['measurement_sha256'],raw_point_count=rr['point_count'],target_hit_count=sem['hit_counts'][str(ids[0])],target_positive_hit=sem['ray_hit'][str(ids[0])],sensor_transform=m['sensor_transform'],raw_sensor_transform=raw['sensor_transform'],offline_geometry=t,detection=None,occlusion=None,free_space=None,awareness=None,scope='SCRIPTED_DYNAMIC_SAMPLE_RETURN_AND_OFFLINE_GEOMETRY_ONLY',training_allowed=False,online_allowed=False,formal_sc=False);arms[a].append(z);out.append(z);counts['frames']+=1;counts['raw_points']+=rr['point_count'];counts[a+':hit_positive']+=bool(z['target_hit_count']);counts[a+':zero_returns']+=not z['target_hit_count']
    check(all(len(v)==H for v in arms.values()),'dynamic roster incomplete')
    if binding is not None:
        ref=out[0]['offline_geometry']
        check(all(x['offline_geometry']['target_id']==ref['target_id'] and x['offline_geometry']['target_bbox']==ref['target_bbox'] and x['offline_geometry']['ego_bbox']==ref['ego_bbox'] for x in out),'survey-bound actor identity drift')
    if snapshot_bound:
        anchor=arms['A'][0]['offline_geometry']['ego_pose'];blocker=arms['B'][0]['offline_geometry']
        check(all(pose_close(x['offline_geometry']['ego_pose'],anchor) for x in out),'dynamic ego moved during scripted capture')
        check(all(x['offline_geometry']['occluder_id']==blocker['occluder_id'] and x['offline_geometry']['occluder_bbox']==blocker['occluder_bbox'] and pose_close(x['offline_geometry']['occluder_pose'],blocker['occluder_pose']) for x in arms['B']),'dynamic occluder changed during capture')
    for j in range(H):
        ref=arms['A'][j];matches={};max_d=0.;max_r=0.;bad_fields={}
        for a in ('AA','B'):
            x=arms[a][j];r0=ref['offline_geometry'];r1=x['offline_geometry'];bad=[]
            for k in ('target_id','target_bbox','ego_bbox','scripted_target_distance_m'):
                if r1[k]!=r0[k]:bad.append(k)
            for k,u,v in [('target_pose',r0['target_pose'],r1['target_pose']),('ego_pose',r0['ego_pose'],r1['ego_pose']),('sensor_transform',ref['sensor_transform'],x['sensor_transform']),('raw_sensor_transform',ref['raw_sensor_transform'],x['raw_sensor_transform'])]:
                err,ang=pose_error(u,v);max_d=max(max_d,err);max_r=max(max_r,ang)
                if not (pose_close(u,v) if snapshot_bound else u==v):bad.append(k)
            if snapshot_bound and not pose_close(r0['commanded_target_pose'],r1['commanded_target_pose']):bad.append('commanded_target_pose')
            matches[a]=not bad;bad_fields[a]=bad;counts[a+':reported_pose_mismatch_steps']+=bool(bad)
        matched=all(matches.values());counts['reported_triplet_match_steps']+=matched;counts['reported_triplet_mismatch_steps']+=not matched
        counts['snapshot_verified_triplet_steps']+=bool(snapshot_bound and matched and not raw_only)
        if not matched and not raw_only:raise ValueError(f'dynamic paired pose mismatch: source={source} step={j} fields={bad_fields} max_position_delta_m={max_d:.9g} max_angle_delta_deg={max_r:.9g}; recapture with snapshot contract or explicitly --raw-only')
        counts['AA_semantic_byte_matches']+=ref['semantic_sha256']==arms['AA'][j]['semantic_sha256']
        for a in ('A','AA','B'):
            z=arms[a][j];z.update(reported_triplet_pose_match=matched,reported_pair_pose_matches=matches,reported_pose_mismatch_fields=bad_fields,max_reported_pose_delta_m=max_d,max_reported_angle_delta_deg=max_r,snapshot_bound=snapshot_bound,snapshot_verified_triplet=bool(snapshot_bound and matched and not raw_only),raw_only=bool(raw_only),paired_supervision_allowed=False)
            z['digest']=canonical_digest(z)
    if not raw_only:check(snapshot_bound,'strict dynamic export requires same-frame snapshot contract; use --raw-only for legacy capture')
    check(not pose_close(arms['A'][0]['offline_geometry']['target_pose'],arms['A'][-1]['offline_geometry']['target_pose']),'dynamic target did not move')
    return out,dict(counts),family

def run(sources,out, *, raw_only=False):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() or not sources:raise ValueError('dynamic source roster/output')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));families=set();counts=Counter();receipts=[]
    try:
        with (tmp/'rows.jsonl').open('x') as f:
            for d in sources:
                rr,c,family=replay(d,raw_only=raw_only);check(family not in families,'duplicate dynamic geometry/profile');families.add(family);counts.update(c);receipts.append(dict(path=str(Path(d).resolve()),summary_sha256=file_sha(Path(d)/'summary.json'),family=family))
                for r in rr:f.write(json.dumps(r,allow_nan=False)+'\n')
        s=dict(scope='DYNAMIC_SCRIPTED_SENSOR_EVIDENCE_REVIEW_ONLY',source_roster=receipts,geometry_profile_families=len(families),raw_only=bool(raw_only),counts=dict(counts),files={'rows.jsonl':file_sha(tmp/'rows.jsonl')},detection_labels=0,occlusion_labels=0,free_space_labels=0,awareness_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(s,indent=2));tmp.rename(out);return s
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--raw-only',action='store_true',help='Preserve single-frame measurements; never treat mismatched geometry as paired supervision');a=p.parse_args();print(run(a.source,a.output,raw_only=a.raw_only))
