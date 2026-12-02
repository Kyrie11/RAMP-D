import copy,json,sys
from pathlib import Path
import numpy as np
import pytest
from test_phase7bc_response_path import record
from rampd_core.datasets.response_clock import window_clock,sampled_condition_span,POLICY
from rampd_core.datasets.response_path import rows_v3,tighten_sample_support
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.planning_coverage import minimum_cover,opportunity_signature
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_response_path import encode,encode_anchor,encode_signal_oracle,library_paths
from export_response_contract_sample import run

def reclock(r,steps):
    ts=[0.]
    for dt in steps:ts.append(ts[-1]+dt)
    scene=r['scene'];scene['manifest']['timestamps']=ts
    for t in scene['tracks']:
        for s,x in zip(t['states'],ts):s['timestamp']=x
    for s in scene['map_context']['signals']:s['timestamp_s']=ts[s['timestep']]
    return r

def test_jitter_and_history_gap():
    r=reclock(record(),[.10002]*40);a=next(rows_v3(r));assert a['clock_review']['accepted'];assert a['sample_times'][1]-a['sample_times'][0]==pytest.approx(.10002)
    r=reclock(record(),[.1]*4+[.2]+[.1]*35);a=next(x for x in rows_v3(r) if x['actor_id']=='A');assert a['clock_review']['history_start_index']==5;assert a['inputs']['history']['stationary_age_lower_s']==pytest.approx(.5);assert a['inputs']['history']['age_left_censored']
    r=reclock(record(),[.1]*15+[.2]+[.1]*24);assert not window_clock(r['scene']['manifest']['timestamps'],10)['accepted'];
    with pytest.raises(ValueError,match='FUTURE_STEP'):list(rows_v3(r))
    assert window_clock([i*.103 for i in range(41)],10)['reason']=='FUTURE_PHASE_OUTSIDE_TOLERANCE'
    with pytest.raises(ValueError):window_clock([0.,0.,1.],0,1)

def test_anchor_and_signal_causal_contract():
    r=record();a=next(x for x in rows_v3(r) if x['actor_id']=='A');q=copy.deepcopy(r);q['scene']['tracks'][2]['states'][20]['x']=15.;q['scene']['map_context']['signals'][20]['state']='LANE_STATE_STOP';b=next(x for x in rows_v3(q) if x['actor_id']=='A');assert np.array_equal(encode_anchor(a),encode_anchor(b));assert encode(a)[0]==encode(b)[0];assert not np.array_equal(encode_signal_oracle(a),encode_signal_oracle(b));assert sampled_condition_span([True,True,None,True,False,True])==pytest.approx([0,.1,0,0,0,0]);assert a['offline_reference']['targets']['first_sampled_start']==first_sample_support(a['offline_reference']['displacement_hits']);assert not a['offline_reference']['tightening_applied']

def test_declared_tightening_no_imputation():
    v=[False,None,False];d=[.1,None,.1];t=[0,.1,.2];assert tighten_sample_support(v,d,t)==first_sample_support(v);assert tighten_sample_support(v,d,t,verified_speed_cap=1)['allowed']==[True,False,False,False]

def test_mixed_history_opportunity_extrema():
    cell=lambda v,m=None,t=None:dict(verdict=v,margin=m,completion=t)
    r={w:dict(history=['silence'],policies={'p':c}) for w,c in [('good',cell('PASS',2,2)),('slow',cell('PASS',1,4)),('bad',cell('FAIL')),('copy',cell('PASS',2,2))]};s=minimum_cover(r,preserve_opportunities=True);assert set(s['selected'])=={'good','slow','bad'};assert opportunity_signature(r,s['selected'])==opportunity_signature(r,r)

def test_export_reports_gap_without_aborting(tmp_path,monkeypatch):
    import export_response_contract_sample as script
    records=[record('a','training'),record('b','validation'),reclock(record('c','training'),[.1]*15+[.2]+[.1]*24)]
    entries=[dict(split=r['scene']['manifest']['split'],scenario_id=r['scene']['manifest']['scenario_id']) for r in records];p=tmp_path/'manifest.json';p.write_text(json.dumps(dict(records=entries)))
    monkeypatch.setattr(script,'validate_manifest',lambda m:None);monkeypatch.setattr(script,'stream_records',lambda m,selected_ids:iter(r for r in records if r['scene']['manifest']['scenario_id'] in selected_ids));monkeypatch.setattr(script,'write_sample',lambda row,r,path:path.write_bytes(b'diagnostic'))
    out=tmp_path/'sample';s=run(p,out,2,10);assert s['clock_policy']==POLICY;assert s['counts']['training/clock_rejected/FUTURE_STEP_OUTSIDE_TOLERANCE']==1;assert s['counts']['validation/clock_accepted']==1;assert len((out/'clock_review.jsonl').read_text().splitlines())==3;assert s['training_allowed'] is False
    from verify_response_contract_sample import run as verify
    report=verify(out);assert report['anchors']==3 and report['geometry']['resource']==2
    with (out/'response_v3.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='output hash mismatch'):verify(out)
