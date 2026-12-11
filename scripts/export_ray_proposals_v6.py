#!/usr/bin/env python3
"""Existing raw LiDAR cluster proposals + offline geometric association evidence.
Do not infer detector negatives, awareness, free space, or guaranteed separation.
"""
import argparse,itertools,json,math,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from produce_dynamic_ray_coverage import verify_roster,verify_capture,sha
from rampd_core.datasets.split_manifest import canonical_digest


def rotation(pitch,yaw,roll):
    # CARLA/Unreal left-handed transform convention: yaw +x toward +y,
    # positive pitch raises the forward vector; positive roll lowers +y.
    p,y,r=map(math.radians,(pitch,yaw,roll));cp,sp,cy,sy,cr,sr=math.cos(p),math.sin(p),math.cos(y),math.sin(y),math.cos(r),math.sin(r)
    return np.array([[cp*cy,cy*sp*sr-sy*cr,-cy*sp*cr-sy*sr],[cp*sy,sy*sp*sr+cy*cr,-sy*sp*cr+cy*sr],[sp,-cp*sr,cp*cr]])

def rot(p):return rotation(*(p[k] for k in ('pitch','yaw','roll')))
def xyz(p):return np.array([p[k] for k in ('x','y','z')])

def box_coords(points,pose,bbox):
    local=(points-xyz(pose))@rot(pose);return (local-np.array(bbox['center_xyz']))@rotation(*bbox['rotation_deg'])


def proposal_evidence(row):
    """Fixed geometric match of EXISTING public cluster AABBs. Conservative
    support for an association, not an independently calibrated detector.
    The box padding is a review tolerance, not an accuracy claim.
    """
    raw=row['public_raw_measurement'];m=row['semantic_teacher_measurement'];t=row['offline_teacher'];hits=m['hit_counts'][str(t['target_id'])];pad=.05
    candidates=[]
    for j,c in enumerate(raw['clusters']):
        a=np.asarray(c['sample_aabb'],float)
        if a.shape!=(3,2) or not np.isfinite(a).all() or (a[:,0]>a[:,1]).any() or c['point_count']<3:raise ValueError('cluster AABB')
        corners=np.array(list(itertools.product(*a)));world=corners@rot(raw['sensor_transform']).T+xyz(raw['sensor_transform'])
        p=box_coords(world,t['target_pose'],t['target_bbox']);inside=bool((np.abs(p)<=np.array(t['target_bbox']['extent_xyz'])+pad).all())
        if not inside:continue
        other=False
        for actor in ('ego','occluder'):
            if t[actor+'_pose'] is None:continue
            q=box_coords(world,t[actor+'_pose'],t[actor+'_bbox']);e=np.array(t[actor+'_bbox']['extent_xyz'])+pad
            other|=bool(((q.min(0)<=e)&(q.max(0)>=-e)).all())
        if not other:candidates.append(j)
    # Two independent ray channels cannot be matched point-by-point. A
    # geometrically compatible proposal AND semantic positive is evidence only.
    return dict(compatible_proposal_indices=candidates,proposal_association_positive=True if candidates and hits>0 else None,semantic_hit_count=hits,proposal_count=len(raw['clusters']),association_scope='GEOMETRIC_PROPOSAL_COMPATIBILITY_AND_SAME_FRAME_SEMANTIC_POSITIVE_NOT_DETECTOR',detection=None,awareness=None,free_space=None,occlusion=None)


def run(source,out,*,metadata_only=False):
    source,out=map(Path,(source,out));sp=source/'survey.json';survey=json.loads(sp.read_text());roster=json.loads((source/'roster.json').read_text());verify_roster(sp,roster)
    records=list(map(json.loads,(source/'admission.jsonl').open()));cases=roster['cases'];
    if len(records)!=len(cases) or any(any(rec.get(k)!=v for k,v in case.items()) for rec,case in zip(records,cases)):raise ValueError('admission roster')
    out.mkdir(parents=True,exist_ok=False);counts=Counter();p=out/'rows.jsonl';ep=out/'episodes.jsonl'
    with p.open('x') as f,ep.open('x') as g:
        for case,rec in zip(cases,records):
            if rec['status']!='C1_REPLAY_PASS':counts[case['split']+':failed_or_unadmitted']+=1;continue
            d=source/case['case_id'];h=sha(d/'summary.json')
            if h!=rec['summary_sha256']:raise ValueError('capture receipt')
            if not metadata_only:
                rows,_,fam=verify_capture(sp,survey,roster,case,d)
                if fam!=rec['family'] or len(rows)!=rec['frames']:raise ValueError('capture replay identity')
            s=json.loads((d/'summary.json').read_text());seq=defaultdict(list);split=case['split'];counts[split+':captures']+=1
            if len(s['rows'])!=rec['frames']:raise ValueError('summary roster')
            for row in s['rows']:
                m=row['semantic_teacher_measurement'];raw=row['public_raw_measurement'];z=proposal_evidence(row);arm=m['arm'];time=m['time_s'];hist=seq[arm]
                if m['step']!=len(hist) or hist and not hist[-1]['time_s']<time or m['frame']!=raw['frame']:raise ValueError('frame alignment')
                target=dict(split=split,case_id=case['case_id'],family=rec['family'],arm=arm,step=m['step'],time_s=time,frame=m['frame'],source_summary_sha256=h,raw_sha256=raw['measurement_sha256'],raw_replayed=not metadata_only,public_proposal_reference=dict(file=raw['file'],frame=m['frame']),**z,training_allowed=False,formal_sc=False,online_allowed=False);target['digest']=canonical_digest(target);f.write(json.dumps(target,allow_nan=False)+'\n');hist.append(target);counts[split+':frames']+=1;counts[split+':'+arm+':positive']+=z['proposal_association_positive'] is True;counts[split+':'+arm+':unknown']+=z['proposal_association_positive'] is None
            for arm,rr in seq.items():
                first=next((x for x in rr if x['proposal_association_positive'] is True),None)
                # Earliest PROVED positive is not actual first detection;
                # unknown earlier samples may also contain a positive.
                g.write(json.dumps(dict(split=split,case_id=case['case_id'],arm=arm,first_positive_evidence_s=None if first is None else first['time_s'],first_positive_evidence_step=None if first is None else first['step'],observed_window_s=[rr[0]['time_s'],rr[-1]['time_s']],first_actual_detection_s=None,guaranteed_separation_s=None,training_allowed=False,formal_sc=False))+'\n')
    result=dict(scope='EXISTING_CLUSTER_PROPOSAL_GEOMETRIC_ASSOCIATION_REVIEW',raw_replayed=not metadata_only,counts=dict(counts),files={x.name:sha(x) for x in (p,ep)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--metadata-only',action='store_true');a=p.parse_args();print(json.dumps(run(a.source,a.output,metadata_only=a.metadata_only),indent=2))
