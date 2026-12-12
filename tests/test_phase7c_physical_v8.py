"""Real feature/export/cache code on a controlled numerical fixture, not WOMD replay."""
import copy, json, math
import pytest,torch
from test_common_factual_feature_contract import fixture_source,BASE
from rampd_core.datasets.split_manifest import stream_records,canonical_digest
from rampd_core.datasets.feature_contract import build_features
from rampd_core.datasets.factual_dataset import prepare,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_event_views import start_support
from audit_factual_raw_event_parity import compare
from export_frozen_factual_views import run as export,views
from derive_womd_physical_v5 import validate_resume_cache


def boundary_source(tmp_path):
    reader,decoder,m=fixture_source(tmp_path)
    def decode(raw):
        scene=decoder(raw);scene.timestamps_seconds=[i/10 for i in range(33)]
        for tr in scene.tracks:
            tr.states=[copy.copy(tr.states[min(j,len(tr.states)-1)]) for j in range(33)]
        # Ego reference exactly zero; displacement at knot 14 slightly above .5m,
        # yet float32 local position subtraction rounds it BELOW .5m.
        for j,z in enumerate(scene.tracks[0].states):z.center_x=0.;z.center_y=0.;z.velocity_x=0.;z.velocity_y=0.
        x,y=40.000663,20.001071
        for j,z in enumerate(scene.tracks[1].states):
            k=j-2;z.center_x=x+(.3 if k==14 else .6 if k>=15 else 0.);z.center_y=y+(.4000011920929 if k==14 else .8 if k>=15 else 0.);z.velocity_x=0.;z.velocity_y=0.
        return scene
    return reader,decode,m


def test_real_pipeline_boundary_14_vs_15(tmp_path):
    reader,decoder,m=boundary_source(tmp_path);r=next(stream_records(m,reader=reader,decoder=decoder));f=build_features(r,horizon=30,history_steps=3,max_map=16);f['training_allowed']=r['scene']['manifest']['split']=='training'
    j=f['actor_ids'].index('2');b=collate([f]);a,c=start_support(b['inputs'],b['target'],b['valid']);assert a[0,j].nonzero().flatten().tolist()==[15]
    q=compare(f,r);assert not q['issues'];z=q['representation_differences'][0];assert z['kind']=='start_support_mismatch' and z['flips'][0]['knot']==14
    assert z['flips'][0]['raw_m']>.5>z['flips'][0]['cached_m']
    view,_=views(f,r);actor=next(z for z in view['actors'] if z['actor_id']=='2');assert [i for i,v in enumerate(actor['first_sampled_displacement']['allowed']) if v]==[14]
    bad=copy.deepcopy(f);bad['targets']['xy'][j][13][0]-=.00002
    assert compare(bad,r)['issues']
    cache=tmp_path/'cache';prepare(m,cache,horizon=30,history_steps=3,max_map=16,strict_geometry=True,reader=reader,decoder=decoder)
    o=tmp_path/'views';s=export(cache,o,reader=reader,decoder=decoder);assert s['raw_replay_counts']['representation:start_support_mismatch']==2 and s['accepted']==2
    assert s['numeric_target_source']=='RAW_OBSERVED_BINARY64'
    from export_raw_motion_evidence import run as raw
    root=tmp_path/'join';root.mkdir();o.rename(root/'factual_views');raw(cache,root/'raw_motion_evidence',reader=reader,decoder=decoder)
    from audit_independent_label_links import cross_factual_raw
    q,_=cross_factual_raw(root);assert q['disagreements']==[]
    from rampd_core.learning.factual_event_views import raw_start_targets,partial_start_from_targets
    rawrow=next(x for x in map(json.loads,(root/'raw_motion_evidence'/'rows.jsonl').open()) if x['scenario_id']==f['scenario_id'])
    allowed,cohort=raw_start_targets(f,rawrow);assert allowed[j].nonzero().flatten().tolist()==[14]
    xy=b['target'][:,None].repeat(1,2,1,1,1).requires_grad_();logits=torch.zeros(1,2,requires_grad=True);pred=dict(xy=xy,logits=logits)
    assert partial_start_from_targets(pred,b['inputs'],allowed[None],cohort[None],torch.zeros_like(cohort[None]))==(None,0)
    loss,n=partial_start_from_targets(pred,b['inputs'],allowed[None],cohort[None],cohort[None]);assert n>0;loss.backward();assert torch.isfinite(xy.grad).all()
    # Row tampering cannot be repaired by merely hashing the altered target.
    badraw=copy.deepcopy(rawrow);v=next(a for a in badraw['actors'] if a['actor_id']=='2');v['targets']['first_sampled_displacement']['allowed']=[i==15 for i in range(31)];badraw['digest']=canonical_digest({k:v for k,v in badraw.items() if k!='digest'})
    with pytest.raises(ValueError,match='replay'):raw_start_targets(f,badraw)


def test_resume_refuses_wrong_cache_or_completed_partition(tmp_path):
    reader,decode,m=fixture_source(tmp_path);out=tmp_path/'part';out.mkdir();(out/'FAILED.json').write_text('{}');s=prepare(m,out/'cache',**BASE,reader=reader,decoder=decode,strict_geometry=True)
    h=file_sha(out/'cache'/'summary.json');assert validate_resume_cache(out,m,s['settings'])==s
    with pytest.raises(ValueError,match='settings'):validate_resume_cache(out,m,dict(s['settings'],horizon=30))
    (out/'summary.json').write_text('{}')
    with pytest.raises(ValueError,match='failed partition'):validate_resume_cache(out,m,s['settings'])
    (out/'summary.json').unlink();(out/'cache'/'training.jsonl').open('a').write('\n')
    with pytest.raises(ValueError,match='bytes mismatch'):validate_resume_cache(out,m,s['settings'])
    assert file_sha(out/'cache'/'summary.json')==h


def test_v7_existing_declared_sources_review(tmp_path):
    from test_phase7c_physical_v7 import template
    from export_roadwork_physical_v6 import run as closure
    from export_declared_observation_support_v7 import run as obs
    from export_roadwork_closure_geometry_v7 import run as geo
    from export_roadwork_remaining_v7 import run as controller
    from audit_required_physical_v8 import observation,roadwork
    src=tmp_path/'templates';src.mkdir();rows=[template(sp,mech,g) for sp,g in [('training','A'),('validation','B')] for mech in ('CLOSURE_OR_ALTERNATIVE','DIRECTION_CUE','NARROW_OR_SHIFT','HUMAN_CONTROL_CUE')];p=src/'templates.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows));(src/'summary.json').write_text(json.dumps(dict(templates_sha256=file_sha(p),rows=len(rows),formal_rule_labels=False)))
    c=tmp_path/'declared';o=tmp_path/'obs';g=tmp_path/'geometry';r=tmp_path/'controller';closure(src,c);obs(c,o);geo(src,g);controller(src,r)
    assert observation(o,c)['rows']==4
    assert roadwork(g,'geometry',src)['rows']==2
    assert roadwork(r,'controller',src)['rows']==6
    with (r/'rows.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='source bytes'):roadwork(r,'controller',src)


def test_v7_exact_teacher_review(tmp_path):
    from export_physical_deferral_v7 import run as gen
    from export_restricted_continuous_time_v7 import run as start
    from audit_required_physical_v8 import teacher,common_go
    a=tmp_path/'deferral';b=tmp_path/'start';gen(a);start(b)
    r=teacher(a);assert r['cells']=={'PASS':100,'FAIL':364} and r['viability_denominator']==6 and r['deadline_denominator']==3 and r['unknown_viability_gradient']==r['unknown_deadline_gradient']==0.
    assert common_go(b)['rows']==6


# Reuse original raw parser fixtures; this is not a CARLA run.
from test_phase7c_ray_site_fix import survey

def test_existing_sensor_review(survey,tmp_path,monkeypatch):
    from test_phase7c_physical_v7 import test_combined_ray_raw_replay_and_strict_history
    from audit_required_physical_v8 import sensor
    test_combined_ray_raw_replay_and_strict_history(survey,tmp_path,monkeypatch)
    r=sensor(tmp_path/'combined');assert r['rows']==6 and r['counts']['training:frames']==120


def test_native_review_keeps_unknown_and_only_binds_archived_certificate(tmp_path):
    from audit_required_physical_v8 import native
    from export_native_prefix_v6 import common_prefix_cells
    d=tmp_path/'native';d.mkdir();c=d/'fixture.json';c.write_text('{}');ref=dict(status='GENERATED',root=str(d),file=c.name,sha256=file_sha(c))
    paths=[[[0,0],[0,0]],[[0,0],[1,0]]];obs={'a':['left','end'],'b':['right','end']};v={('a',0):'PASS',('a',1):'FAIL',('b',0):'FAIL',('b',1):'UNKNOWN'}
    cells=common_prefix_cells(obs,paths,v);r=dict(family='f',split='training',task={'worlds':{w:{'observations':o} for w,o in obs.items()}},paths=paths,evidence=[dict(world=w,path_index=i,status=status,certificate=ref,margin_components={'fixture':1} if status=='PASS' else None) for (w,i),status in v.items()],common_control_prefix_cells=cells,restricted_bank_viability=-1,declared_task_viability_positive=None,general_deferral=None,training_allowed=False,online_allowed=False,formal_sc=False)
    r['digest']=canonical_digest(r);p=d/'rows.jsonl';p.write_text(json.dumps(r)+'\n');(d/'summary.json').write_text(json.dumps(dict(families=1,counts={'training:families':1,'training:positive_families':0},files={p.name:file_sha(p)},training_allowed=False,formal_sc=False)))
    a=native(d);assert a['counts']['training:cell:UNKNOWN']==1 and a['counts']['training:positive_families']==0
    assert a['scope']=='ARCHIVED_CERTIFICATE_BYTES_AND_FINITE_POLICY_REPLAY_NOT_NEW_NATIVE_PROOF'
    c.write_text('{"changed":1}')
    with pytest.raises(ValueError,match='certificate bytes'):native(d)
