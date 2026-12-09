import json,sys
from pathlib import Path
import pytest,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from produce_model_independent_labels import preflight,finalize,PATHS
from export_native_task_components import bank_value
from audit_independent_label_links import projected_stats
from export_declared_mechanism_views import arm

def test_production_preflight_and_atomic_receipt(tmp_path):
    c={k:str(tmp_path/k) for k in PATHS};c.update(crossing_train=[str(tmp_path/'train')],crossing_dev=[str(tmp_path/'dev')],projected_mode='roster',certificate_sha256='bad')
    assert not preflight(c)['ready']
    for k in PATHS:Path(c[k]).touch()
    for k in ('crossing_train','crossing_dev'):Path(c[k][0]).mkdir()
    assert preflight(c)['invalid']==['certificate_sha256'];c['certificate_sha256']=file_sha(Path(c['certificates']));assert preflight(c)['ready']
    stage=tmp_path/'stage';stage.mkdir();out=tmp_path/'published';cat={'sources':[{'kind':'raw','path':str(stage/'raw')}]};q={'sources':[{'kind':'raw','calculation':'INTEGRITY_ONLY_SOURCE_NOT_SUPPLIED','source_path':str(stage/'raw')}]};links={'raw_factual':{'counts':{},'disagreements':[]}}
    for n in ('catalog.json','quality.json','links.json','production_config.json'):(stage/n).write_text('{}')
    with pytest.raises(ValueError,match='replay incomplete'):finalize(stage,out,c,cat,q,links)
    assert not out.exists();q['sources'][0]['calculation']='FULL_REPLAY';r=finalize(stage,out,c,cat,q,links)
    assert not stage.exists() and not r['all_model_independent_labels_complete'] and not r['physical_authorization'];assert json.loads((out/'catalog.json').read_text())['sources'][0]['path']==str(out/'raw')

def test_projected_pair_portable_and_censor(tmp_path):
    from test_incident_response import spec
    from rampd_core.datasets.incident_response import paired
    from rampd_core.datasets.projected_pair_contract import paired_labels
    from collections import Counter
    r=list(paired_labels(paired(spec()|{'split':'training'},steps=30)));p=tmp_path/'pairs.jsonl';c=Counter()
    for q in r:
        c[q['split']+':'+q['intervention']]+=1;c['common_ticks']+=sum(q['paired_motion_mask']);c['unknown_ticks']+=len(q['paired_motion_mask'])-sum(q['paired_motion_mask']);c['external_invariant_pairs']+=q['external_event_invariance_mask']
    p.write_text(''.join(json.dumps(q)+'\n' for q in r));(tmp_path/'summary.json').write_text(json.dumps({'source_pairs':1,'counts':dict(c)}));assert projected_stats(tmp_path)['source_replay'] is False
    r[0]['paired_position_delta_m'][0][0]+=1;r[0]['digest']=canonical_digest({k:v for k,v in r[0].items() if k!='digest'});p.write_text(''.join(json.dumps(q)+'\n' for q in r))
    with pytest.raises(ValueError,match='paired longitudinal effect'):projected_stats(tmp_path)

def test_declared_mechanism_and_native_scope():
    a=arm(6,0,'no_move');assert a['counts']['HORIZON_END'] and a['counts']['long_wait_episodes'] and not a['counts']['contact_slabs'];assert all(len(x['axis_margin'])==6 for x in a['steps'])
    assert bank_value([{'viability':0},{'viability':-1}])==-1 and bank_value([{'viability':0}])==0 and bank_value([{'viability':1},{'viability':-1}])==1

def test_dynamic_raw_replay(tmp_path):
    from rampd_core.public_frame_contract import semantic_ray_hits
    from rampd_core.public_lidar_clusters import lidar_cluster_frame
    from export_dynamic_ray_views import run
    src=tmp_path/'source';src.mkdir();rs=[];f=0;pose=dict(x=0.,y=0.,z=0.,pitch=0.,yaw=0.,roll=0.);bb=dict(center_xyz=[0.,0.,0.],extent_xyz=[1.,1.,1.],rotation_deg=[0.,0.,0.]);dist=[22.,21.7]
    for a in ('A','AA','B'):
        for j,d in enumerate(dist):
            f+=1;t=f*.05;ids=[11,12] if a=='B' else [11];raw=np.zeros((1,4),dtype='<f4').tobytes();sem=b''
            (src/f'semantic_{f}.bin').write_bytes(sem);(src/f'raw_{f}.bin').write_bytes(raw)
            m=semantic_ray_hits(expected_frame=f,expected_time=t,frame=f,timestamp=t,raw=sem,actor_ids=ids);m.update(arm=a,step=j,sensor_transform=pose,file=f'semantic_{f}.bin')
            q=lidar_cluster_frame(raw,frame=f,timestamp=t,expected_frame=f,expected_time=t);q.update(measured_frame=f,measured_timestamp_s=t,sensor_transform=pose,file=f'raw_{f}.bin')
            z=dict(target_id=11,target_pose=pose|{'x':d},ego_pose=pose,target_bbox=bb,ego_bbox=bb,occluder_id=12 if a=='B' else None,occluder_pose=pose if a=='B' else None,occluder_bbox=bb if a=='B' else None,scripted_target_distance_m=d);rs.append(dict(semantic_teacher_measurement=m,public_raw_measurement=q,offline_teacher=z))
    s=dict(scope='SCRIPTED_DYNAMIC_SEMANTIC_RAYS_NOT_DETECTION',status='ALIGNED_SCRIPTED_DYNAMIC_RAYS',motion_profile='approach',target_distances_m=dist,fixed_delta_s=.05,paired_raw=True,cleanup_errors=[],source={'opendrive_sha256':'a'},site={},rows=rs,training_allowed=False,online_allowed=False,formal_sc=False);(src/'summary.json').write_text(json.dumps(s));r=run([src],tmp_path/'out',raw_only=True);assert r['counts']['frames']==6 and r['detection_labels']==0
    rows=[json.loads(x) for x in (tmp_path/'out'/'rows.jsonl').open()];assert all(x['target_positive_hit'] is None and x['awareness'] is None for x in rows)

def test_affine_margin_interior_contact():
    from rampd_core.affine_margin_teacher import affine_separating_margin
    from fractions import Fraction as Q
    a=(-4,0,-2,2);b=(4,0,6,2);c=(0,0,2,2)
    assert affine_separating_margin(a,b,c,c)==(Q(-2),Q(1,2))
    assert affine_separating_margin(a,a,c,c)[0]==2
    assert affine_separating_margin((-2,0,0,2),(-2,0,0,2),c,c)[0]==0

def test_projected_roster_ledger(tmp_path,monkeypatch):
    import generate_projected_roster as g
    from test_incident_response import spec
    from test_common_factual_feature_contract import fixture_source
    _,_,m=fixture_source(tmp_path);mf=tmp_path/'manifest.json';mf.write_text(json.dumps(m));r=m['records'];
    def stream(m,selected_ids,on_geometry_reject,**kw):
        for x in r:
            if x['split']=='validation':on_geometry_reject({'record':x,'issues':['fixture geometry rejection']})
            else:yield {'scene':{'manifest':{'scenario_id':x['scenario_id']}},'row':x}
    def construct(rec,**kwargs):
        x=rec['row'];p=kwargs['clock_profile'];s=spec()|dict(family_id=x['scenario_id'],split=x['split'],source_digest=x['record_sha256'],clock_profile=p)
        if p=='late_receipt':s['receipts']['e']='4.5'
        return s
    monkeypatch.setattr(g,'stream_records',stream);monkeypatch.setattr(g,'from_record',construct);monkeypatch.setattr(g,'route_integrity',lambda _:dict(ok=True,approximate_joins=False));monkeypatch.setattr(g,'verify_route_source',lambda *_:dict(ok=True));out=tmp_path/'out';z=g.run(mf,out);assert z['attempts']==12 and z['accepted']==6;assert g.audit_roster(mf,out)['accepted']==6
    p=out/'admission.jsonl';p.write_text(p.read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError,match='receipt binding'):g.audit_roster(mf,out)

def test_portable_float_tolerance_not_label_tolerance():
    from export_raw_motion_evidence import compare_targets
    x={'first_sampled_displacement':None,'last_window_path_speed':{'mean_path_mps':5.,'drop_ge_1mps':True}};y={'first_sampled_displacement':None,'last_window_path_speed':{'mean_path_mps':5.+1e-14,'drop_ge_1mps':True}}
    assert compare_targets(x,y)[0]==1
    y['last_window_path_speed']['drop_ge_1mps']=False
    with pytest.raises(ValueError,match='raw target mismatch'):compare_targets(x,y)
