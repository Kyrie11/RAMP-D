import sys,copy,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.finite_discovery_audit import audit_replay,exclusion_targets,DeferredSelector,compatible_bundles
from rampd_core.public_rule_memory import observer_hypothesis_views
import pytest


def finite():
    t={'horizon':2,'worlds':{'a':{'observations':['a','s']},'b':{'observations':['b','s']}}};p=((0.,0.),(0.,0.));q=((0.,0.),(1.,0.));r=((1.,0.),(0.,0.));paths=(p,q,r);v={(w,x):'UNKNOWN' for w in t['worlds'] for x in paths};v['a',p]=v['b',q]='PASS';v['a',r]='FAIL';return t,paths,v


def test_bundle_budget_and_oracle_replay():
    t,p,v=finite();w=tuple(t['worlds']);assert len(compatible_bundles(t,w,p))==5
    costs={c:0. if v[c]=='PASS' else 2. for c in v} # diagnostic only
    assert not audit_replay(t,w,p,v,costs,max_checks=3)['bundle_found']
    r=audit_replay(t,w,p,v,costs,max_checks=4);assert r['bundle_found'] and r['checks']==4 and r['unique_prefixes']==3


def test_exclusion_unknown_is_not_physical_failure():
    t,p,v=finite();w=tuple(t['worlds']);rows=exclusion_targets(t,w,p,v,[])
    u=next(r for r in rows if r['world']=='a' and r['path']==p[1]);assert u['unknown_retired']==2 and u['physical_fail_witness_retired']==0
    f=next(r for r in rows if r['world']=='a' and r['path']==p[2]);assert f['physical_fail_witness_retired']==1
    v['a',p[0]]='UNKNOWN';assert all(r['discovery_progress'] is None for r in exclusion_targets(t,w,p,v,[]))


def test_deferred_selector_one_call_and_no_removed_cells():
    t,p,v=finite();w=tuple(t['worlds']);calls=[];cheap={c:0. for c in v};s=DeferredSelector(t,w,cheap,lambda r,o:(calls.append((r,o)) or {}),cheap_checks=2)
    remaining=list(v);observed=[]
    for _ in range(4):
        c=s(tuple(remaining),tuple(observed));assert c in remaining;remaining.remove(c);observed.append((*c,v[c]))
    assert len(calls)==1 and len(calls[0][1])==2 and len(calls[0][0])==4


def test_observer_views_do_not_reactivate_expired_rule():
    def msg(rev,receipt,start,end,value):return dict(resource='r',revision=rev,issue=0,receipt=receipt,effective=start,expiry=end,value=value)
    old=msg(0,0,0,2,'OPEN');new=msg(1,2,2,5,'CLOSED');r=observer_hypothesis_views([old,new],{'a':{'other':[old]},'b':{'other':[old,new]}},3)
    assert r['worlds']['a']['ego']==r['worlds']['b']['ego'];assert not r['worlds']['a']['others']['other']['active'];assert r['worlds']['a']['others']['other']['history'][0]['value']=='OPEN';assert r['worlds']['b']['others']['other']['active']['r']['value']=='CLOSED';assert not r['support_update_allowed']


def test_persistent_feedback_assignment_matched():
    import torch
    from rampd_core.learning.public_track_inputs import build_track_inputs
    from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
    from rampd_core.learning.joint_decoder import FactualJointModel
    from rampd_core.learning.persistent_actor_modes import PersistentActorModes
    from rampd_core.learning.joint_response_rollout import JointResponseRollout
    a=dict(id='ego',category='vehicle',state=[0.,0.,0.,0.,0.,2.,1.]);b=dict(id='other',category='vehicle',state=[3.,0.,0.,0.,0.,2.,1.]);maps=[dict(id='lane',kind='lane',start=[0.,0.],end=[10.,0.],successors=0,predecessors=0)]
    x,m=build_track_inputs([dict(time_s=0.,actors=[a,b])],'ego',maps,horizon=3,mode='TRACKED_PUBLIC',cutoff_time_s=0.)
    net=FactualJointModel(d=16,modes=3,neighbors=4);c=ResourcePredictionCycle(net,PersistentActorModes(copy.deepcopy(net)),JointResponseRollout(copy.deepcopy(net)));cand=torch.cat((torch.ones(1,3,2)*2.,x['dt'][...,None]),-1);polys={'r':[[1.,-3.],[5.,-3.],[5.,3.],[1.,3.]]}
    pre,_=c.score(x,{'p':cand},polys,improved=False,forecast='persistent_pre');post,_=c.score(x,{'p':cand},polys,improved=True);assert pre['p']['assignment_receipt']==post['p']['assignment_receipt']


def test_v2_motion_prefix_common_and_cv_delay():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required for probe import')
    from probe_dynamic_task_value import families,forecast
    for name,t,b in families(True):
        starts={tuple(tuple(v) for v in z['obstacles'][0]['motion_segments'][0]['velocity']) for z in t['worlds'].values()};assert len(starts)==1
        if name=='slow':
            a,_,m=forecast(t,b[:1],None,'cv',0.,time.perf_counter()+10.,prefix_v2=True);d,_,n=forecast(t,b[:1],None,'cv',1.5,time.perf_counter()+10.,prefix_v2=True);assert m['estimated_actor_ids']==[] and n['estimated_actor_ids']==['other'];assert a and d


def test_native_fixed_bank_work_lower_bound_stops_without_dispatch():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    from rampd_core.multistage_resource_planner import search
    t,b=task_and_bank();r=search(t,INITIAL,tuple(t['worlds']),0,b,first=True,max_checks=7,stop_when_no_bundle=True)
    assert r['checks']==r['integrations']==0 and not r['completion_certified'] and r['status']=='UNKNOWN' and r['finite_stop_reason']=='MINIMUM_MISSING_CHECKS_EXCEED_BUDGET'


def test_start_features_do_not_use_future_targets():
    from train_indexed_start_diagnostic import features
    d=dict(leader_candidates=[dict(gap_m=2.,relative_speed_mps=-1.)],recorded_signal_hypotheses=[dict(current_recorded_state='LANE_STATE_STOP')],lane_hypotheses=['a'],leader_candidates_truncated=False,targets={'first_sampled_start':{'allowed':[True,False]}})
    x=features(d,'geometry_context');d['targets']['first_sampled_start']['allowed']=[False,True]
    assert x==features(d,'geometry_context') and features(d,'mapfree')[0]==1.
