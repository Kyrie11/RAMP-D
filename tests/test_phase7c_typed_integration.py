import copy,json,sys
from pathlib import Path
import pytest
import numpy as np
from rampd_core.learning.curve_supervision import aggregate_prefix_grid
from rampd_core.learning.public_cell_order import compatible_cell_order
from rampd_core.public_frame_contract import semantic_ray_hits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_grid_requires_complete_policy_and_keeps_unknown():
    p=((0.,0.),(0.,.1));q=((0.,0.),(0.,-.1));w=('a','b');cells={(a,z):dict(verdict='PASS' if (a,z) in [('a',p),('b',q)] else 'UNKNOWN',margin=.2 if (a,z) in [('a',p),('b',q)] else None) for a in w for z in (p,q)}
    r=aggregate_prefix_grid(w,(p,q),cells,1);assert r['root_viability']==1 and (r['lower'],r['upper'])==(1,2)
    for k,c in cells.items():
        if c['verdict']=='UNKNOWN':c['verdict']='FAIL'
    r=aggregate_prefix_grid(w,(p,q),cells,1);assert (r['lower'],r['upper'])==(1,1)
    r=aggregate_prefix_grid(w,(p,q),cells,2);assert r['root_viability']==0 and r['lower'] is None
    cells.pop(('a',p))
    with pytest.raises(ValueError):aggregate_prefix_grid(w,(p,q),cells,1)


def test_order_groups_public_prefix_without_dropping_cells():
    p=((0.,0.),(0.,.1));q=((0.,0.),(0.,-.1));r=((0.,.1),(0.,0.));s={(w,z):0. for w in ('a','b') for z in (p,q,r)};s['a',p]=.9;s['b',q]=.8;s['b',r]=1.
    order=compatible_cell_order(('a','b'),(p,q,r),s,1)
    assert order[:2]==[('a',p),('b',q)] and set(order)==set(s) and len(order)==len(s)
    s.pop(('a',p))
    with pytest.raises(ValueError):compatible_cell_order(('a','b'),(p,q,r),s,1)


def test_semantic_teacher_positive_only_missing_and_clock():
    dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('cos','<f4'),('id','<u4'),('tag','<u4')]);a=np.zeros(2,dtype=dt);a['id']=[11,11]
    q=dict(expected_frame=9,expected_time=.45,frame=9,timestamp=.45,raw=a.tobytes(),actor_ids=[11,12]);r=semantic_ray_hits(**q)
    assert r['ray_hit']=={'11':True,'12':None} and r['hit_counts']=={'11':2,'12':0} and r['detection'] is None and r['free_space'] is None
    assert semantic_ray_hits(**(q|{'frame':10}))['ray_hit']=={'11':None,'12':None}
    with pytest.raises(ValueError):semantic_ray_hits(**(q|{'raw':b'123'}))


def test_replayed_declared_protocol_no_current_target_in_features(tmp_path):
    from export_typed_supervision_smoke import controller_targets
    from probe_actuated_joint_context import run
    from types import SimpleNamespace
    p=tmp_path/'actuated.json';run(SimpleNamespace(output=p));d=json.loads(p.read_text());r=controller_targets(d);assert len(r)==464
    assert all('event_mark' not in x['inputs'] and 'declared_message_delivery' not in x['inputs'] for x in r)
    bad=copy.deepcopy(d);bad['cases'][0]['rows'][1]['worlds'][0]['controller']['command']['version']=99
    with pytest.raises(ValueError):controller_targets(bad)


def test_lidar_actual_measured_clock_rejects_tamper(tmp_path):
    from audit_carla_lidar_receipt import audit
    from rampd_core.public_frame_contract import lidar_public_frame
    raw=np.zeros((1,4),dtype='<f4').tobytes();r=lidar_public_frame(expected_frame=1,expected_time=.05,frame=1,timestamp=.05,raw=raw);r.update(file='lidar_1.bin',measured_frame=1,measured_timestamp_s=.05);(tmp_path/'lidar_1.bin').write_bytes(raw)
    s=dict(scope='STATIONARY_CARLA_RAW_LIDAR_NO_DETECTION_OR_REAL_WORLD_CALIBRATION',cleanup_errors=[],rows=[r]);p=tmp_path/'summary.json';p.write_text(json.dumps(s));assert audit(tmp_path)['independently_checkable_measured_clock_frames']==1
    r['measured_timestamp_s']=.06;p.write_text(json.dumps(s))
    with pytest.raises(ValueError):audit(tmp_path)
