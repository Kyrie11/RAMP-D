"""Scope regressions for recovery, task memory, profiling and input identities."""
import functools,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_mapfree_recovery_keeps_original_roster_and_no_geometry(tmp_path):
    from test_phase6c_a2_map import _admission_fixture
    from rampd_core.datasets.split_manifest import stream_records,geometry_coverage
    from rampd_core.datasets.factual_dataset import file_sha
    from recover_mapfree_factual import run,rows
    m,reader,decoder=_admission_fixture(tmp_path);stream=functools.partial(stream_records,reader=reader,decoder=decoder)
    rejected=[];good=list(stream(m,on_geometry_reject=rejected.append));ids={r['scene']['manifest']['scenario_id'] for r in good}
    source=tmp_path/'source';source.mkdir();manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(m))
    a=geometry_coverage(m,[r['scenario_id'] for r in m['records']],ids,rejected)
    (source/'summary.json').write_text(json.dumps(dict(raw_source_sha256=file_sha(manifest),geometry_admission=a)))
    r=run(source,manifest,tmp_path/'recovered',stream=stream)
    assert set(r['recovered_ids'])=={'bad-xy','bad-poly','missing-map'} and not r['geometry_admitted']
    for line in (tmp_path/'recovered/mapfree_motion.jsonl').read_text().splitlines():
        q=json.loads(line);assert q['scenario_id'] not in ids and not q['training_allowed'] and not q['geometry_known']
    assert r['counts']['training:start']==3 and r['counts']['training:speed_drop']==3
    with pytest.raises(ValueError):list(stream(m,factual_without_map=True,on_geometry_reject=lambda z:None))
    with pytest.raises(ValueError):list(rows(good[0]))


def test_mapfree_retains_raw_hash_guard(tmp_path):
    from test_phase6c_a2_map import _admission_fixture
    from rampd_core.datasets.split_manifest import stream_records
    m,reader,decoder=_admission_fixture(tmp_path);m['records'][1]['record_sha256']='a'*64
    with pytest.raises(ValueError,match='raw record changed'):list(stream_records(m,reader=reader,decoder=decoder,selected_ids=['bad-xy'],factual_without_map=True))


def test_resource_registry_explicit_unknown_and_binding():
    from rampd_core.learning.rolling_resource_history import PublicSampledResourceRegistry
    r=PublicSampledResourceRegistry('task',['a'],['r']);r.advance(0,{('a','r'):True});p=r.advance(1,{('a','r'):False});assert p['rows'][0]['past_exit_allowed']==[True]
    p=r.advance(2,{});assert p['rows'][0]['contact_allowed']==[False,True] and not p['support_update_allowed']
    with pytest.raises(ValueError):r.advance(4,{})
    with pytest.raises(ValueError):r.advance(3,{('b','r'):True})
    assert r.snapshot()['tick']==2
    assert r.advance(3,{('a','r'):True})['rows'][0]['past_exit_allowed']==[True]


def test_declared_contact_delivery_guard():
    from probe_integrated_state_cycle import sampled_contacts
    a=dict(id='a',category='vehicle',state=[0.,0.,0.,0.,0.,2.,1.]);p=dict(actor=a,source_time_s=1.,received_time_s=1.2,channel='DECLARED_VISIBILITY');poly={'r':[[-1,-1],[1,-1],[1,1],[-1,1]]}
    assert sampled_contacts([p],1.,poly,['a'])=={}
    assert sampled_contacts([p],1.2,poly,['a'])=={} # past, not current
    assert sampled_contacts([dict(p,received_time_s=1.)],1.,poly,['a'])=={('a','r'):True}


def test_fixed_scoring_skips_unused_encoder_inputs(monkeypatch):
    import probe_carla_planner_actuation as p
    class Fake:
        offset=0;support=('w',);has_inherited=False
        def plan(self,paths,**kw):return dict(status='UNKNOWN')
    monkeypatch.setattr(p,'build_track_inputs',lambda *a,**k:pytest.fail('fixed path should not construct neural features'))
    r,w=p.plan_scored_cycle(Fake(),[((0.,0.),)],[],[],{},None,None,'fixed',1.,1)
    assert r['status']=='UNKNOWN' and not w['prediction_work']


def test_presence_and_paths_do_not_export_certificate(monkeypatch):
    from rampd_core.multistage_resource_planner import ResourceExecution
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    t,_=task_and_bank();e=ResourceExecution(t,INITIAL,[sum(x)/2 for x in INITIAL]);assert not e.has_inherited and e.inherited_paths()==()
    e._prior={'policy':{'w':{'path':[(0.,0.)],'certificates':object()}}}
    assert e.has_inherited and e.inherited_paths()==(((0.,0.),),)


def test_search_zero_budget_timing():
    from rampd_core.multistage_resource_planner import search
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    t,p=task_and_bank();r=search(t,INITIAL,t['worlds'],0,p,soft_seconds=0.)
    assert not r['completion_certified'] and r['checks']==r['integrations']==0
    assert all(v>=0 for v in r['timing_breakdown'].values())


def test_preflight_file_vs_canonical_digest(tmp_path):
    from test_phase6c_a2_map import _admission_fixture
    from audit_phase7c_inputs import run
    from rampd_core.datasets.split_manifest import canonical_digest
    from rampd_core.datasets.factual_dataset import file_sha
    base,_,_=_admission_fixture(tmp_path);cache=tmp_path/'cache';cache.mkdir();b=tmp_path/'run';b.mkdir();d=tmp_path/'derived';d.mkdir()
    (cache/'manifest.json').write_text(json.dumps(base));(cache/'summary.json').write_text('{}');(b/'weights.pt').write_bytes(b'fixture')
    (b/'training_report.json').write_text(json.dumps(dict(weights_sha256=file_sha(b/'weights.pt'),cache_summary_sha256=file_sha(cache/'summary.json'),cache_manifest_sha256=canonical_digest(base))))
    stale=dict(base,records=[dict(r) for r in base['records']]);stale['records'][-1].update(scenario_id='new-val',record_sha256='f'*64,record_index=12)
    sp=tmp_path/'stale.json';sp.write_text(json.dumps(stale,indent=2));(d/'summary.json').write_text(json.dumps(dict(raw_source_sha256=file_sha(sp),output_sha256={})))
    r=run(cache,b,sp,d,sp);assert r['status']=='PASS' and r['stale_manifest_file_sha256']!=r['stale_manifest_canonical_sha256']
    p=tmp_path/'different_serialization.json';p.write_text(json.dumps(stale));assert run(cache,b,sp,d,p)['status']=='FAIL'
