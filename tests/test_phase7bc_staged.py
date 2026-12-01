import json,sys,copy,os
from pathlib import Path
import pytest
from rampd_core.planning_coverage import lazy_verified
from rampd_core.datasets.world_distribution import proposal_on_support,coupled_mark_mass
from rampd_core.datasets.factual_dataset import iter_cache_rows,load_cache,file_sha
from rampd_core.datasets.split_manifest import canonical_digest,SCHEMA

def cell(v,road=2.,collision=1.):return dict(verdict=v,margins={'road':road,'collision':collision} if v=='PASS' else None,completion=4 if v=='PASS' else None)

def test_lazy_rejects_only_proved_candidate_then_full_support():
    table={('a','bad'):cell('PASS'),('b','bad'):cell('FAIL'),('a','ok'):cell('PASS',3,1),('b','ok'):cell('PASS',2,4)};r=lazy_verified(['a','b'],['bad','ok'],lambda w,p:table[w,p]);assert r['policy']=='ok' and r['checks']==4 and r['certified_component_minima']=={'road':2,'collision':1};assert r['trace'][2]['world']=='b';assert lazy_verified(['a','b'],['bad','ok'],lambda w,p:table[w,p],budget=3)['status']=='UNKNOWN_BUDGET'

def test_lazy_unknown_not_infeasible():
    assert lazy_verified(['x'],['p'],lambda w,p:cell('UNKNOWN'))['status']=='UNKNOWN';assert lazy_verified(['x'],['p'],lambda w,p:cell('FAIL'))['status']=='INFEASIBLE_FINITE'
    with pytest.raises(ValueError):lazy_verified(['x'],['p'],lambda w,p:dict(verdict='PASS'))

def test_joint_marks_and_zero_weight_support():
    a=proposal_on_support([.1,.2,.7],[0,1],support_complete=False);assert a['proposed_mark_probabilities'] is None and a['unrepresented_mass']==pytest.approx(.7)
    a=proposal_on_support([.1,.2,.7],[0,1],support_complete=True);assert a['proposed_mark_probabilities']==pytest.approx([1/3,2/3,0]);assert a['hard_support_unchanged']
    a=proposal_on_support([0,0,1],[0,1],support_complete=True);assert a['proposed_mark_probabilities'] is None
    b=coupled_mark_mass([0,1],[0,1],[.5,.5]);assert b['independent_unsupported_mass']==pytest.approx(.5)
    b=coupled_mark_mass([0,1,1],[0,1,0],[.5,.5,0]);assert b['independent_unsupported_mass']==pytest.approx(.25) and (1,0) in b['joint']

def test_stream_cache_roster_and_pilot_limit(tmp_path):
    records=[];accepted=[];files={}
    for split,n in [('training',3),('validation',1)]:
        rows=[]
        for i in range(n):
            sid=split+str(i);d=canonical_digest(sid);q=dict(scenario_id=sid,split=split,shard=split+'/x',record_index=i,record_sha256=d);records.append(q);accepted.append(q);rows.append(dict(scenario_id=sid,split=split,source_digest=d,training_allowed=split=='training'))
        p=tmp_path/(split+'.jsonl');p.write_text(''.join(json.dumps(r)+'\n' for r in rows));files[split]=file_sha(p)
    m=dict(schema=SCHEMA,scope='BOUNDED_OFFICIAL_DIRECTORY_PILOT',root=str(tmp_path),records=records);(tmp_path/'manifest.json').write_text(json.dumps(m));s=dict(schema='rampd.factual_cache.v1',manifest_sha256=canonical_digest(m),accepted=accepted,files=files);(tmp_path/'summary.json').write_text(json.dumps(s));assert len(list(iter_cache_rows(tmp_path)))==4
    with pytest.raises(ValueError,match='pilot cache too large'):load_cache(tmp_path,max_rows=1)
    s['accepted'].append(accepted[0]);(tmp_path/'summary.json').write_text(json.dumps(s));
    with pytest.raises(ValueError,match='accepted identity'):list(iter_cache_rows(tmp_path))

def test_native_moving_obstacle_scope():
    from fractions import Fraction as Q
    from rampd_core.curved_branch_reference import obstacle_box,_time_interval
    t=_time_interval(Q(1,3),Q(2,3));assert Q(t.lo)<=Q(1,3) and Q(t.hi)>=Q(2,3)
    w=dict(obstacle=((1.,3.),(1.,3.)),obstacle_velocity=((-.1,.1),(0.,.2)))
    outer=obstacle_box(w,Q(1),Q(2));inner=obstacle_box(w,Q(2),Q(2),inner=True);assert outer[0][0]<=.8 and outer[0][1]>=3.2 and inner[0][0]>=1.2 and inner[0][1]<=2.8
    with pytest.raises(ValueError):obstacle_box(w,Q(1),Q(2),inner=True)
