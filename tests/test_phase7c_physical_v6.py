import json,hashlib
from pathlib import Path
from fractions import Fraction as Q
import pytest
from rampd_core.datasets.split_manifest import canonical_digest
from export_sampled_reentry_v6 import risk_rows,run as reentry_run
from export_native_prefix_v6 import common_prefix_cells
from export_roadwork_physical_v6 import build,run as roadwork_run,CLOCK_PROFILES
from produce_turn_conflict_v6 import plan as turn_plan
from probe_sumo_crossing_intervention import VARIANTS
from export_ray_proposals_v6 import proposal_evidence
from rampd_core.roadwork_templates import template_from_manifest_row


def test_reentry_actual_time_and_unknown(tmp_path):
    times=[.01,.11,.21001,.31,.41];k=('s','actor','r')
    x=list(risk_rows(k,times,[True,False,None,False,True]))[0]
    assert x['cutoff_time_s']==.11 and x['first_reentry_allowed']==[1,3] and x['first_reentry_times_s']==[.21001,.41]
    assert x['reentry_allowed']==[True] and x['history_state']['past_exit_allowed']==[True]
    r=dict(scenario_id='s',split='training',source_digest='src',resource_id='r',sample_times=times,occupancy=[dict(actor_id='actor',sampled_contact=[True,False,None,None,False])]);r['digest']=canonical_digest(r)
    d=tmp_path/'geometry';d.mkdir();p=d/'geometry_signal.jsonl';p.write_text(json.dumps(r)+'\n');(d/'summary.json').write_text(json.dumps(dict(raw_source_replayed=True,output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()})))
    out=tmp_path/'out';s=reentry_run([d],out);assert s['counts']['training:ambiguous']==1
    z=json.loads((out/'rows.jsonl').read_text());assert z['first_reentry_allowed']==[0,1,2] and not z['training_allowed']
    with pytest.raises(ValueError,match='sample clock'):list(risk_rows(k,[0,0],[True,False]))


def test_finite_common_prefix_not_general_negative():
    p=[[(0,0),(0,0)],[(0,0),(1,0)]];obs={'a':['left','end'],'b':['right','end']};v={('a',0):'PASS',('a',1):'FAIL',('b',0):'FAIL',('b',1):'PASS'}
    c=common_prefix_cells(obs,p,v);assert [x['verdict'] for x in c]==['PASS','PASS','FAIL']
    v['b',1]='UNKNOWN';assert [x['verdict'] for x in common_prefix_cells(obs,p,v)]==['UNKNOWN','UNKNOWN','FAIL']
    obs['b'][0]='left';assert all(x['verdict']=='FAIL' for x in common_prefix_cells(obs,p,v))
    with pytest.raises(ValueError):common_prefix_cells({},[],{})


def test_roadwork_declared_clocks_and_grouping(tmp_path):
    t=template_from_manifest_row(dict(group='DEMO',source_annotation_sha256='x',source_split='train',file_name='f',image_id=1,objects=[]))
    row=dict(template=t,development_split='training',mechanism='CLOSURE_OR_ALTERNATIVE',training_allowed=False,formal_rule_labels=False)
    s=tmp_path/'source';s.mkdir();p=s/'templates.jsonl';p.write_text(json.dumps(row)+'\n'+json.dumps(dict(row,mechanism='DIRECTION_CUE'))+'\n');(s/'summary.json').write_text(json.dumps(dict(templates_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=2,formal_rule_labels=False)))
    out=tmp_path/'out';res=roadwork_run(s,out);assert res['counts']['training:instances']==len(CLOCK_PROFILES) and res['source_video_groups']==1
    data={q['profile']:q for q in map(json.loads,(out/'rows.jsonl').open())};q=data['no_ego_delivery'];assert q['reaction']['A']['ego']['message_available_at_tick'] is None and Q(q['separation']['first_distinguishing_tick_s'])==Q('0.8')
    for q in data.values():
        c=q['pair']['spec']['closure'];assert Q(c['publication'])<=Q(c['effective_off']) and Q(c['effective_on'])<Q(c['effective_off']) and not q['formal_sc']
        assert q['pair']['runs']['A']['frames']==q['pair']['runs']['AA']['frames']


def test_turn_roster_and_scope():
    r=turn_plan();assert len(r)==8 and VARIANTS['turn_conflict']==('east_out','west_out')
    assert not {x['angle_deg'] for x in r if x['split']=='training'} & {x['angle_deg'] for x in r if x['split']=='validation'}


def test_raw_proposal_not_detector():
    pose=dict(x=0,y=0,z=0,pitch=0,yaw=90,roll=0);target=dict(pose,x=0,y=10);box=dict(center_xyz=[0,0,0],extent_xyz=[2,1,1],rotation_deg=[0,0,0]);row=dict(public_raw_measurement=dict(sensor_transform=pose,clusters=[dict(sample_aabb=[[9.5,10.5],[-.2,.2],[-.1,.1]],point_count=4)]),semantic_teacher_measurement=dict(hit_counts={'1':4}),offline_teacher=dict(target_id=1,target_pose=target,target_bbox=box,ego_pose=pose,ego_bbox=box,occluder_pose=None))
    q=proposal_evidence(row);assert q['proposal_association_positive'] is True and q['detection'] is None
    row['semantic_teacher_measurement']['hit_counts']['1']=0;assert proposal_evidence(row)['proposal_association_positive'] is None
