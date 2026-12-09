import copy,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from audit_independent_label_links import projected_stats


def write_projected(d,rr):
    c=Counter()
    for r in rr:
        c[r['split']+':'+r['intervention']]+=1;c['common_ticks']+=sum(r['paired_motion_mask']);c['unknown_ticks']+=len(r['paired_motion_mask'])-sum(r['paired_motion_mask']);c['external_invariant_pairs']+=r['external_event_invariance_mask']
        r['digest']=canonical_digest({k:v for k,v in r.items() if k!='digest'})
    (d/'pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr));(d/'summary.json').write_text(json.dumps(dict(counts=dict(c),source_pairs=len(rr)//3)))


def test_actual_final_tick_route_stop_is_not_censor_suffix(tmp_path):
    from test_incident_response import spec
    from rampd_core.datasets.incident_response import paired
    from rampd_core.datasets.projected_pair_contract import paired_labels
    s=spec();s['split']='training';s['lane']['centerline_length_m']=48.
    p=paired(s,steps=7);assert all(r['stop']=='MODEL_ROUTE_END' and len(r['frames'])==8 for r in p['runs'].values())
    rr=paired_labels(p);assert all(not m['complete'] for r in rr for m in r['marks']);write_projected(tmp_path,rr)
    stats=projected_stats(tmp_path)['coverage'];assert stats['terminal_noncompletion_at_horizon']==5 and stats['truncated_sample_grid_arms']==0 and stats['full_sample_grid_arms']==5
    # Changing the observed end, or a hole in the suffix, is still an error.
    bad=copy.deepcopy(rr);bad[0]['marks'][0]['observed_end_s']='3/5';write_projected(tmp_path,bad)
    with pytest.raises(ValueError,match='projected censor suffix.*family='):projected_stats(tmp_path)
    bad=copy.deepcopy(rr);bad[0]['arms'][0][2]=None;write_projected(tmp_path,bad)
    with pytest.raises(ValueError,match='projected censor suffix'):projected_stats(tmp_path)
    # A genuinely shortened trace may never assert normal horizon completion.
    rr=paired_labels(paired(s,steps=10));rr[0]['marks'][0]['complete']=True;write_projected(tmp_path,rr)
    with pytest.raises(ValueError,match='projected censor suffix'):projected_stats(tmp_path)


def dynamic_fixture(d, *, snapshot=False, mismatch=False):
    from rampd_core.public_frame_contract import semantic_ray_hits
    from rampd_core.public_lidar_clusters import lidar_cluster_frame
    from export_dynamic_ray_views import CAPTURE_CONTRACT
    d.mkdir();rs=[];f=0;pose=dict(x=0.,y=0.,z=0.,pitch=0.,yaw=0.,roll=0.);bb=dict(center_xyz=[0.,0.,0.],extent_xyz=[1.,1.,1.],rotation_deg=[0.,0.,0.]);dist=[22.,21.7]
    for a in ('A','AA','B'):
        for j,x in enumerate(dist):
            f+=2 if snapshot else 1;t=f*.05;ids=[11,12] if a=='B' else [11];raw=np.zeros((1,4),dtype='<f4').tobytes();sem=b''
            (d/f'semantic_{f}.bin').write_bytes(sem);(d/f'raw_{f}.bin').write_bytes(raw)
            m=semantic_ray_hits(expected_frame=f,expected_time=t,frame=f,timestamp=t,raw=sem,actor_ids=ids);m.update(arm=a,step=j,sensor_transform=pose,file=f'semantic_{f}.bin')
            q=lidar_cluster_frame(raw,frame=f,timestamp=t,expected_frame=f,expected_time=t);q.update(measured_frame=f,measured_timestamp_s=t,sensor_transform=pose,file=f'raw_{f}.bin')
            z=dict(target_id=11,target_pose=pose|{'x':x+(.3 if mismatch and a=='B' and j==1 else 0)},ego_pose=pose,target_bbox=bb,ego_bbox=bb,occluder_id=12 if a=='B' else None,occluder_pose=pose if a=='B' else None,occluder_bbox=bb if a=='B' else None,scripted_target_distance_m=x)
            if snapshot:z.update(snapshot_frame=f,commanded_target_pose=pose|{'x':x},semantic_snapshot_pose=pose,raw_snapshot_pose=pose)
            rs.append(dict(semantic_teacher_measurement=m,public_raw_measurement=q,offline_teacher=z))
    s=dict(scope='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION',status='ALIGNED_SCRIPTED_DYNAMIC_RAYS',motion_profile='approach',target_distances_m=dist,fixed_delta_s=.05,paired_raw=True,cleanup_errors=[],source={'opendrive_sha256':'a'},site={},rows=rs,training_allowed=False,online_allowed=False,formal_sc=False)
    if snapshot:s.update(capture_contract=CAPTURE_CONTRACT,sample_delta_s=.1)
    (d/'summary.json').write_text(json.dumps(s));return s


def test_dynamic_bad_pair_not_silently_fixed(tmp_path):
    from export_dynamic_ray_views import run
    from audit_model_independent_round import dynamic_stats
    src=tmp_path/'raw';dynamic_fixture(src,mismatch=True)
    with pytest.raises(ValueError,match='paired pose mismatch.*step=1'):run([src],tmp_path/'strict')
    assert not (tmp_path/'strict').exists()
    r=run([src],tmp_path/'review',raw_only=True);assert r['counts']['frames']==6 and r['counts']['reported_triplet_mismatch_steps']==1 and r['counts']['snapshot_verified_triplet_steps']==0
    a=dynamic_stats(tmp_path/'review');assert a['counts']==r['counts']
    rows=[json.loads(l) for l in (tmp_path/'review'/'rows.jsonl').open()];assert all(not z['paired_supervision_allowed'] for z in rows)


def test_dynamic_snapshot_bound_requires_same_command_and_frame(tmp_path):
    from export_dynamic_ray_views import run
    from audit_model_independent_round import dynamic_stats
    src=tmp_path/'new';s=dynamic_fixture(src,snapshot=True);r=run([src],tmp_path/'out');assert r['counts']['snapshot_verified_triplet_steps']==2
    assert dynamic_stats(tmp_path/'out')['counts']['snapshot_verified_triplet_steps']==2
    s['rows'][-1]['offline_teacher']['snapshot_frame']-=1;(src/'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError,match='snapshot/command mismatch'):run([src],tmp_path/'bad')
    src2=tmp_path/'new_bad';dynamic_fixture(src2,snapshot=True,mismatch=True)
    with pytest.raises(ValueError,match='snapshot/command mismatch'):run([src2],tmp_path/'bad2',raw_only=True)


def test_common_sensor_no_private_or_future_inputs(tmp_path):
    from rampd_core.learning.common_supervision_access import common_lidar_input,common_message_input
    src=tmp_path/'source';s=dynamic_fixture(src);m=s['rows'][0]['public_raw_measurement'];raw=(src/m['file']).read_bytes();t=m['time_s'];a=common_lidar_input(m,raw,observed_by_s=t,episode_origin_s=t)
    # A malicious caller passing extra teacher fields cannot change the feature view.
    b=common_lidar_input(m|dict(target_id=123,arm='B',target_hit_count=99,offline_geometry={'secret':1}),raw,observed_by_s=t,episode_origin_s=t)
    assert set(a)==set(b)=={'relative_time_s','points_xyzi'} and np.array_equal(a['points_xyzi'],b['points_xyzi'])
    with pytest.raises(ValueError,match='outside public prefix'):common_lidar_input(m,raw,observed_by_s=t-.01,episode_origin_s=0)
    msg=dict(resource='r',revision=1,issue='0',receipt='2',effective='1',expiry='3',value='closed')
    assert common_message_input([msg],cutoff_s=1)==common_message_input([],cutoff_s=1)
    assert common_message_input([msg],cutoff_s=2)['active']['r']['value']=='closed'


def test_reuse_roster_config_not_confused_with_full(tmp_path):
    from produce_model_independent_labels import config,preflight,PATHS
    c={k:str(tmp_path/k) for k in PATHS};c.update(crossing_train=[str(tmp_path/'tr')],crossing_dev=[str(tmp_path/'va')],certificate_sha256='x',projected_mode='roster_replay',projected_roster_dir=str(tmp_path/'existing'),projected_limit_per_split=30)
    p=tmp_path/'config.json';p.write_text(json.dumps(c));assert config(p)['projected_limit_per_split']==30
    assert 'projected_roster:pairs.jsonl' in preflight(config(p))['missing']
    c['dynamic_raw_only']=True;p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='dynamic_raw_only'):config(p)
