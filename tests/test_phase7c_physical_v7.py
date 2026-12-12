import json,hashlib,itertools,math
from fractions import Fraction as Q
import pytest
import torch
from audit_partial_reentry_v7 import mask_for,loss_demo,run as reentry_audit
from export_sampled_reentry_v6 import run as reentry_export
from export_ray_temporal_v7 import first_support,episode
from export_roadwork_remaining_v7 import build as corridor,run as roadwork_remaining
from export_roadwork_closure_geometry_v7 import build as closure
from export_declared_observation_support_v7 import build as support,separation
from export_native_bank_extension_v7 import extend_paths
from export_restricted_continuous_time_v7 import run as continuous
from export_roadwork_physical_v6 import spec_for,CLOCK_PROFILES
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.roadwork_templates import template_from_manifest_row

def template(split='training',mech='NARROW_OR_SHIFT',group='DEMO'):
    return dict(template=template_from_manifest_row(dict(group=group,source_annotation_sha256='x',source_split='train',file_name='f',image_id=1,objects=[])),development_split=split,mechanism=mech,training_allowed=False,formal_rule_labels=False)

def test_partial_reentry_bin_order_and_gradient(tmp_path):
    assert mask_for([0,2],3)==[False,True,False,True]
    assert loss_demo([False,True,False,True])==pytest.approx(math.log(2))
    assert loss_demo([True]*4) is None
    d=tmp_path/'geo';d.mkdir();p=d/'geometry_signal.jsonl';r=dict(scenario_id='s',split='training',source_digest='src',resource_id='r',sample_times=[0,.1,.2,.3,.4],occupancy=[dict(actor_id='a',sampled_contact=[True,False,None,False,True]),dict(actor_id='b',sampled_contact=[True,False,None,None,False])]);r['digest']=canonical_digest(r);p.write_text(json.dumps(r)+'\n');(d/'summary.json').write_text(json.dumps(dict(raw_source_replayed=True,output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()})))
    reentry_export([d],tmp_path/'labels');s=reentry_audit(tmp_path/'labels',tmp_path/'audit');assert s['categories']=={'training:positive':1,'training:ambiguous':1};assert s['counts']['training:informative_time_support']==2 and s['unknown_occupancy_gradient']==0

def test_first_return_support_exhaustive():
    for bits in itertools.product([True,False,None],repeat=4):
        expected=sorted({next((i for i,b in enumerate(seq) if b),len(seq)) for seq in itertools.product(*[(False,True) if b is None else (b,) for b in bits])});assert first_support(bits)==expected
    e=episode([4.,4.1,4.2,4.3],[0,2,3,0],[None,None,True,None]);assert e['first_sampled_return_index']==1 and e['last_sampled_return_index']==2 and e['transition_count']==2
    assert e['first_compatible_proposal_allowed_mask']==[True,True,True,False,False] and e['first_actual_detection_s'] is None
    with pytest.raises(ValueError):episode([0,.1],[0,0],[True,None])

def test_declared_observation_full_finite_support():
    r=template();specs={p:spec_for(r,p) for p in CLOCK_PROFILES};a=support(specs,30);b=support(specs,15)
    assert a['separation']['upper_s']=='6/5' and b['separation']['upper_s'] is None and b['separation']['lower_s']=='6'
    assert not a['decision_relevance_proved'] and a['general_Tobs_plus'] is None
    assert separation([['x','y']],[['x','z']],[Q(0),Q(1)])['upper_s']=='1'

def test_roadwork_controller_and_geometry(tmp_path):
    a=corridor(template(),0);b=corridor(template('validation',group='VAL'),0);assert a['audit']['ok'] and b['audit']['ok'] and a['physical_family']!=b['physical_family'] and a['human_awareness'] is None
    for seed in range(6):
        z=closure(template(mech='CLOSURE_OR_ALTERNATIVE'),list(CLOCK_PROFILES)[seed%5],seed);s=z['pair']['spec'];assert s['closure']['end']>s['closure']['start'] and z['actual_construction_duration_s'] is None and z['pair']['aa_equal']
    src=tmp_path/'source';src.mkdir();rs=[template('training',k,'A') for k in ('NARROW_OR_SHIFT','DIRECTION_CUE','HUMAN_CONTROL_CUE')]+[template('validation',k,'B') for k in ('NARROW_OR_SHIFT','DIRECTION_CUE','HUMAN_CONTROL_CUE')];p=src/'templates.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rs));(src/'summary.json').write_text(json.dumps(dict(templates_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(rs),formal_rule_labels=False)));s=roadwork_remaining(src,tmp_path/'out');assert s['instances']==6

def test_native_extension_preserves_bank_and_restricted_time(tmp_path):
    old=[[[0,0],[1,0]]];new=[[[0,0],[1,0]],[[0,0],[0,0]]];assert extend_paths(old,new)==[((0,0),(1,0)),((0,0),(0,0))];assert old==[[[0,0],[1,0]]]
    s=continuous(tmp_path/'continuous');assert s['rows']==6 and s['general_deferral_labels']==0
    rows=list(map(json.loads,(tmp_path/'continuous'/'rows.jsonl').open()));assert all(r['viability_positive'] and r['latest_common_go_start_lower_s']==r['latest_common_go_start_upper_s'] and r['general_deferral'] is None for r in rows)

# Real byte-parser fixture from V2, with a mocked supplemental roster planner
# because the synthetic map has no adjacent lanes. Verify both captures via
# actual raw replay and V5 history references; no CARLA executable invoked.
from test_phase7c_ray_site_fix import survey,make_capture

def test_combined_ray_raw_replay_and_strict_history(survey,tmp_path,monkeypatch):
    import export_ray_temporal_v7 as mod
    from produce_dynamic_ray_coverage import freeze,sha,verify_capture
    sp,survey_data,_=survey;survey_data=json.loads(sp.read_text());roster=freeze(sp,[0],[7],50.);orig=tmp_path/'original';sup=tmp_path/'supplement';orig.mkdir();sup.mkdir();(orig/'survey.json').write_bytes(sp.read_bytes());(orig/'roster.json').write_text(json.dumps(roster))
    old=roster['cases'][0];new=dict(roster['cases'][2],case_id='supplement_case',parent_road_id=roster['sites'][0]['road_id']);sr={'cases':[new]};(sup/'roster.json').write_text(json.dumps(sr));monkeypatch.setattr(mod,'plan',lambda _:sr)
    def admit(base,c):
        dest=base/c['case_id'];make_capture(dest,survey_data,dict(c,survey_sha256=roster['survey_sha256']));rows,_,fam=verify_capture(sp,survey_data,roster,c,dest);log=base/(c['case_id']+'.log');log.write_text('');return dict(c,status='C1_REPLAY_PASS',returncode=0,log=log.name,log_sha256=sha(log),summary_sha256=sha(dest/'summary.json'),family=fam,frames=len(rows))
    ledger=[admit(orig,c) if c==old else dict(c,status='CAPTURE_FAILED') for c in roster['cases']];(orig/'admission.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in ledger));(sup/'admission.jsonl').write_text(json.dumps(admit(sup,new))+'\n');out=tmp_path/'combined';res=mod.run(orig,sup,out);assert res['counts']['training:frames']==120 and len(res['retained_failed_cases'])==11 and res['supplement_observation_reference_counts']['training:measurements']==60
    refs=list(map(json.loads,(out/'supplement_observation_references'/'observation_references.jsonl').open()));assert len(refs)==60 and all(all(x['time_s']<r['target_time_s'] for x in r['public_raw_history']) for r in refs)

def test_irreversible_physical_deferral(tmp_path):
    from export_physical_deferral_v7 import run
    s=run(tmp_path/'deferral')
    rows=list(map(json.loads,(tmp_path/'deferral'/'rows.jsonl').open()))
    assert s['rows']==6 and s['general_deferral_labels']==0
    assert [r['restricted_viability'] for r in rows]==[1,0,1,0,1,0]
    assert [Q(r['restricted_irreversible_deferral_lower_s']) for r in rows if r['restricted_viability']==1]==[Q(2),Q(3),Q(3)]
    assert all(r['disjoint_possible_start_sets'] and r['general_deferral'] is None for r in rows)
    assert all(r['restricted_irreversible_deferral_lower_s']==r['restricted_irreversible_deferral_upper_s'] for r in rows)
