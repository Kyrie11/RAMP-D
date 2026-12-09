"""Offline tests: synthetic map / bytes, not CARLA simulator evidence."""
import json,sys,types
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
from dynamic_ray_site_contract import preflight,bind_survey,plan_json,eligible_entry,config_key
from survey_dynamic_ray_sites import run as survey_run
from produce_dynamic_ray_coverage import freeze,verify_roster,execute
from export_dynamic_ray_views import CAPTURE_CONTRACT,replay
from rampd_core.public_frame_contract import semantic_ray_hits
from rampd_core.public_lidar_clusters import lidar_cluster_frame

class Location:
    def __init__(self,x=0.,y=0.,z=0.):self.x=x;self.y=y;self.z=z
class Rotation:
    def __init__(self,pitch=0.,yaw=0.,roll=0.):self.pitch=pitch;self.yaw=yaw;self.roll=roll
class Transform:
    def __init__(self,location,rotation):self.location=location;self.rotation=rotation
class WP:
    def __init__(self,i,s=0.):
        self.i=i;self.s=s;self.road_id=i+100;self.section_id=0;self.lane_id=1;self.lane_type='driving';self.is_junction=i==6
        self.transform=Transform(Location(i*150.+s,0.,0.),Rotation())
    def next(self,d):
        q=WP(self.i,self.s+d)
        # Coarse 5m path stays valid; exact target poses do not.
        if self.i==5 and abs(d-21.7)<1e-6:q.road_id+=1
        return [q]
class Map:
    name='Town06_Opt'
    def get_spawn_points(self):return [Transform(Location(i*150.,0.,.3),Rotation()) for i in range(8)]
    def get_waypoint(self,l,**kwargs):return WP(round(l.x/150.))
    def to_opendrive(self):return '<OpenDRIVE>fake</OpenDRIVE>'
class World:
    def get_map(self):return Map()
    def get_settings(self):return NS(synchronous_mode=False)
    def get_actors(self):return []
    def get_weather(self):return NS()
class Client:
    def __init__(self,*a):pass
    def set_timeout(self,*a):pass
    def get_world(self):return World()
    def get_server_version(self):return '0.9.16'

@pytest.fixture
def survey(tmp_path,monkeypatch):
    carla=NS(Client=Client,Location=Location,Transform=Transform,LaneType=NS(Driving='driving'))
    monkeypatch.setitem(sys.modules,'carla',carla)
    p=tmp_path/'survey.json';r=survey_run('localhost',2000,'Town06_Opt',p)
    return p,r,carla

def test_survey_exact_gate_and_group_count_not_index(survey):
    p,r,carla=survey
    assert len(r['road_groups'])==6 and r['rejected_spawn_indices']==[5,6]
    assert 'ROAD_LANE_OR_JUNCTION' in r['rejection_reasons']['5'] and 'START_IN_JUNCTION' in r['rejection_reasons']['6']
    with pytest.raises(ValueError,match='road group count is not an index'):eligible_entry(r,6)
    assert eligible_entry(r,7)['spawn_index']==7
    with pytest.raises(ValueError,match='NO_ELIGIBLE_LANE.*spawn_index=6'):preflight(World(),carla,6,'approach',20,9.,0.)
    with pytest.raises(ValueError,match='invalid explicit spawn index'):preflight(World(),carla,8,'approach',20,9.,0.)

def test_binding_and_roster_fail_closed(survey):
    p,r,carla=survey
    pose,site,_,positions=preflight(World(),carla,7,'approach',20,9.,1.25);plan=plan_json(pose,positions)
    b=bind_survey(p,World(),r['source'],7,site,'approach',20,9.,1.25,plan);assert b['spawn_index']==7
    with pytest.raises(ValueError,match='map fingerprint'):bind_survey(p,World(),{'opendrive_sha256':'bad'},7,site,'approach',20,9.,1.25,plan)
    plan['target_poses'][0]['x']+=.3
    with pytest.raises(ValueError,match='pose plan mismatch'):bind_survey(p,World(),r['source'],7,site,'approach',20,9.,1.25,plan)
    roster=freeze(p,[0,1,2,3],[4,7],50.);assert len(roster['cases'])==36;verify_roster(p,roster)
    with pytest.raises(ValueError,match='duplicate'):freeze(p,[0],[0],50.)
    with pytest.raises(ValueError,match='separation'):freeze(p,[0],[1],200.)
    roster['cases'].pop()
    with pytest.raises(ValueError,match='binding mismatch'):verify_roster(p,roster)

def make_capture(d,r,case,*,bad=False):
    from dynamic_ray_site_contract import target_distances
    e=eligible_entry(r,case['spawn_index']);plan=e['plans'][config_key(case['profile'],case['offset_m'])];dist=target_distances(case['profile'],20);pose=plan['ego_spawn_pose'];bb=dict(center_xyz=[0.,0.,0.],extent_xyz=[1.,1.,1.],rotation_deg=[0.,0.,0.]);d.mkdir();rows=[];f=0
    for arm in ('A','AA','B'):
        for j,target in enumerate(plan['target_poses']):
            f+=3 if j==0 and arm!='A' else 2;t=f*.05;ids=[11,12] if arm=='B' else [11];raw=np.zeros((1,4),dtype='<f4').tobytes();sem=b'' # valid zero return evidence; must not be filtered
            (d/f'semantic_{f}.bin').write_bytes(sem);(d/f'raw_{f}.bin').write_bytes(raw)
            m=semantic_ray_hits(expected_frame=f,expected_time=t,frame=f,timestamp=t,raw=sem,actor_ids=ids);m.update(arm=arm,step=j,sensor_transform=pose,file=f'semantic_{f}.bin')
            q=lidar_cluster_frame(raw,frame=f,timestamp=t,expected_frame=f,expected_time=t);q.update(measured_frame=f,measured_timestamp_s=t,sensor_transform=pose,file=f'raw_{f}.bin')
            z=dict(target_id=11,target_pose=target,ego_pose=pose,target_bbox=bb,ego_bbox=bb,occluder_id=12 if arm=='B' else None,occluder_pose=plan['blocker_pose'] if arm=='B' else None,occluder_bbox=bb if arm=='B' else None,scripted_target_distance_m=dist[j],snapshot_frame=f,commanded_target_pose=target,semantic_snapshot_pose=pose,raw_snapshot_pose=pose,commanded_blocker_pose=plan['blocker_pose'] if arm=='B' else None)
            rows.append(dict(semantic_teacher_measurement=m,public_raw_measurement=q,offline_teacher=z))
    s=dict(scope='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION',status='ALIGNED_SCRIPTED_DYNAMIC_RAYS',motion_profile=case['profile'],target_distances_m=dist,fixed_delta_s=.05,sample_delta_s=.1,paired_raw=True,cleanup_errors=[],source=r['source'],site=dict(chosen_waypoint=e['waypoint'],chosen_start_projection_audit=e['projection']),rows=rows,training_allowed=False,online_allowed=False,formal_sc=False,map=r['map'],capture_contract=CAPTURE_CONTRACT,capture_geometry_version='EXPLICIT_SITE_AND_BLOCKER_V1',blocker_distance_m=9.,blocker_offset_m=case['offset_m'],site_survey_binding=dict(contract=r['contract'],survey_sha256=case['survey_sha256'],spawn_index=case['spawn_index'],plan=plan,server_version=r['server_version']))
    if bad:s['rows'][-1]['offline_teacher']['commanded_target_pose']=dict(plan['target_poses'][-1],x=-1.)
    (d/'summary.json').write_text(json.dumps(s));return s

def test_capture_driver_retains_all_failures_and_zero_returns(survey,tmp_path,monkeypatch):
    import produce_dynamic_ray_coverage as g
    p,r,carla=survey;roster=freeze(p,[0],[7],50.);rp=tmp_path/'roster.json';rp.write_text(json.dumps(roster));counter=0
    def fake_run(cmd,**kwargs):
        nonlocal counter
        counter+=1;d=Path(cmd[cmd.index('--output')+1]);case=next(c for c in roster['cases'] if c['case_id']==d.name)
        if counter==1:return NS(returncode=1) # failure before capture directory exists
        make_capture(d,r,dict(case,survey_sha256=roster['survey_sha256']),bad=counter==2)
        return NS(returncode=0)
    monkeypatch.setattr(g.subprocess,'run',fake_run)
    out=tmp_path/'out';rep=execute(p,rp,out,'localhost',2000,True,True)
    admission=[json.loads(x) for x in (out/'admission.jsonl').read_text().splitlines()];assert len(admission)==12 and [x['status'] for x in admission[:2]]==['CAPTURE_FAILED','C1_REPLAY_FAILED']
    assert len(rep['successes'])==10 and not rep['all_conditions_admitted'] and rep['C3']=='NOT_EVALUATED' and rep['C4']=='NOT_EVALUATED'
    assert rep['by_split']['training']['admitted']==4 and rep['by_split']['validation']['admitted']==6
    assert sum(x['arm_counts']['B']['zero'] for x in rep['by_split'].values())==200
    assert len(json.loads((out/'family_split_manifest.json').read_text())['families'])==10
    rr=[json.loads(x) for x in (out/'dynamic_expanded_views'/'rows.jsonl').read_text().splitlines()];assert len(rr)==600 and all(x['target_positive_hit'] is None and x['detection'] is None and x['training_allowed'] is False for x in rr)
    with pytest.raises(ValueError,match='snapshot/command mismatch'):replay(out/roster['cases'][1]['case_id'])

def test_capture_driver_halts_after_missing_summary(survey,tmp_path,monkeypatch):
    import produce_dynamic_ray_coverage as g
    p,r,carla=survey;roster=freeze(p,[0],[7],50.);rp=tmp_path/'roster.json';rp.write_text(json.dumps(roster));calls=[]
    def fake_run(cmd,**kwargs):
        calls.append(cmd);Path(cmd[cmd.index('--output')+1]).mkdir();return NS(returncode=1)
    monkeypatch.setattr(g.subprocess,'run',fake_run)
    out=tmp_path/'out';rep=execute(p,rp,out,'localhost',2000,True,True)
    rr=[json.loads(x) for x in (out/'admission.jsonl').read_text().splitlines()]
    assert len(calls)==1 and len(rr)==12 and rr[0]['status']=='CLEANUP_OR_SUMMARY_FAILED' and all(x['status']=='NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE' for x in rr[1:])
    assert not rep['successes'] and not (out/'dynamic_expanded_views').exists()

def test_survey_bound_foreign_tick_and_raw_corruption(survey,tmp_path):
    p,r,_=survey;roster=freeze(p,[0],[7],50.);case=dict(roster['cases'][0],survey_sha256=roster['survey_sha256']);d=tmp_path/'capture';s=make_capture(d,r,case)
    assert replay(d)[1]['snapshot_verified_triplet_steps']==20
    raw=d/s['rows'][0]['public_raw_measurement']['file'];raw.write_bytes(np.ones((1,4),dtype='<f4').tobytes())
    with pytest.raises(ValueError,match='dynamic raw replay|dynamic cluster'):replay(d)
    raw.write_bytes(np.zeros((1,4),dtype='<f4').tobytes())
    s['rows'][20]['semantic_teacher_measurement']['frame']+=1
    with (d/'summary.json').open('w') as f:json.dump(s,f)
    with pytest.raises(ValueError,match='global tick schedule'):replay(d)

def test_existing_capture_replay_and_recover_without_new_carla(survey,tmp_path,monkeypatch):
    import produce_dynamic_ray_coverage as g
    from audit_existing_ray_coverage import run
    import shutil
    p,r,carla=survey;roster=freeze(p,[0],[7],50.);rp=tmp_path/'roster.json';rp.write_text(json.dumps(roster));calls=[];original_run=g.subprocess.run
    def fake_run(cmd,**kwargs):
        if '--output' not in cmd:return original_run(cmd,**kwargs)
        calls.append(cmd);d=Path(cmd[cmd.index('--output')+1]);case=next(c for c in roster['cases'] if c['case_id']==d.name)
        make_capture(d,r,dict(case,survey_sha256=roster['survey_sha256']));return NS(returncode=0)
    monkeypatch.setattr(g.subprocess,'run',fake_run)
    out=tmp_path/'out';rep=execute(p,rp,out,'localhost',2000,True,True);assert len(calls)==12
    check=run(out,tmp_path/'review');assert check['captures']==12 and check['frames']==720 and not check['recovered_missing_export'] and len(calls)==12
    # Simulate interrupted report generation, preserve raw capture and ledger.
    (out/'coverage.json').unlink();(out/'family_split_manifest.json').unlink();shutil.rmtree(out/'dynamic_expanded_views')
    check=run(out,tmp_path/'recovered');assert check['recovered_missing_export'] and check['frames']==720 and not (out/'coverage.json').exists() and len(calls)==12
    lines=(out/'admission.jsonl').read_text().splitlines();(out/'admission.jsonl').write_text('\n'.join(lines[:-1])+'\n')
    with pytest.raises(ValueError,match='incomplete/reordered'):run(out,tmp_path/'incomplete')
