import math
import pytest
import torch
from rampd_core.datasets.response_evidence import history_features,projected_gap,support_outcome,event_before
from rampd_core.datasets.world_distribution import partial_coupled_mark_mass
from rampd_core.learning.response_hazard import hazard_log_mass,support_nll,mix_world_crossing

def state(x,v,valid=True,heading=0.):return dict(x=x,y=0.,vx=v,vy=0.,valid=valid,heading=heading,length=4.,width=2.)

def test_cutoff_future_mutation_and_censored_age():
    s=[state(0,1),state(0,0),state(0,0),state(10,10)];t=[0.,.1,.2,.3];a=history_features(s,t,2);assert a['stationary_age_lower_s']==pytest.approx(.1) and not a['age_left_censored'];s[3]=state(-100,0,False);assert history_features(s,t,2)==a
    s[0]['valid']=False;assert history_features(s,t,2)['age_left_censored'];s[2]['valid']=False;assert history_features(s,t,2)['stationary_age_lower_s'] is None

def test_gap_oriented_projection():
    assert projected_gap(state(0,0),state(10,0))==pytest.approx(6.)
    assert projected_gap(state(0,0),state(10,0,heading=math.pi/2))==pytest.approx(7.)

def test_censoring_and_previous_tick_only():
    s=dict(allowed=[True,False,True,True],known=True);assert support_outcome(s) is None and event_before(s,1)==0 and event_before(s,2) is None
    s=dict(allowed=[False,False,True,False],known=True);assert support_outcome(s)==1 and event_before(s,1)==0 and event_before(s,2)==1
    assert support_outcome(dict(allowed=[True,False,False],known=True))==0
    with pytest.raises(ValueError):support_outcome(dict(allowed=[True,False],known=False))

def test_survival_mass_and_partial_label_gradient():
    z=torch.zeros((3,2),requires_grad=True);m=hazard_log_mass(z).exp();assert torch.allclose(m,torch.tensor([[.25,.5,.25]]*3));a=torch.tensor([[True,False,False],[False,True,True],[True,True,True]]);loss,n=support_nll(z,a);assert n==2 and float(loss.detach())==pytest.approx(-math.log(.25*.75)/2);loss.backward();assert torch.isfinite(z.grad).all() and (z.grad[-1]==0).all();assert support_nll(z,a|True)==(None,0)
    assert torch.allclose(hazard_log_mass(torch.tensor([[1000.,-1000.]])).exp().sum(-1),torch.ones(1))

def test_partial_world_mass_and_hypothesis_firewall():
    p=[dict(world_id='a',event=0,observation=1,weight=.3),dict(world_id='b',event=1,observation=0,weight=.4),dict(world_id='zero',event=2,observation=2,weight=0.)];r=partial_coupled_mark_mass(p,unknown_mass=.3);assert r['status']=='UNKNOWN_INCOMPLETE_PROPOSAL' and sum(r['joint'].values())==pytest.approx(.7) and r['world_ids']==['a','b','zero'] and (2,2) in r['joint'];assert (0,0) not in r['joint']
    with pytest.raises(ValueError):partial_coupled_mark_mass(p,unknown_mass=0.)
    w=[dict(world_id='a',weight=.7,crossing_probability=.2,provenance='PROPOSED_WORLD_NOT_LOGGED_TRUTH')];r=mix_world_crossing(w,unknown_mass=.3);assert r['lower']==pytest.approx(.14) and r['upper']==pytest.approx(.44) and r['status']=='UNKNOWN';w[0]['provenance']='LOGGED_TRUTH'
    with pytest.raises(ValueError):mix_world_crossing(w,unknown_mass=.3)

def test_raw_response_cutoff_features_invariant_to_future():
    from rampd_core.datasets.response_evidence import response_rows
    import copy
    def st(x,t,valid=True):return dict(state(x,0,valid),timestamp=t,observed=t<=1.)
    lane=dict(kind='lane',feature_id='L',vertices=[dict(x=-20.,y=0.),dict(x=30.,y=0.)],successors=[],predecessors=[],attributes={})
    r=dict(scene=dict(manifest=dict(scenario_id='S',coordinate_frame='world',source_digest='d',split='validation',current_time_index=1,timestamps=[0.,1.,2.,3.]),tracks=[dict(track_id='E',is_sdc=True,category='vehicle',states=[st(10,0),st(10,1),st(11,2),st(12,3)]),dict(track_id='A',is_sdc=False,category='vehicle',states=[st(0,0),st(0,1),st(0,2),st(1,3)])],map_context=dict(scenario_id='S',coordinate_frame='world',source_map_sha256='m',primitives=[lane],signals=[dict(timestep=1,timestamp_s=1.,lane_id='L',state='LANE_STATE_STOP'),dict(timestep=2,timestamp_s=2.,lane_id='L',state='LANE_STATE_GO')])) )
    x=list(response_rows(r,horizon=2))[0];rr=copy.deepcopy(r);rr['scene']['tracks'][1]['states'][3]['x']=0.;rr['scene']['map_context']['signals'][1]['state']='LANE_STATE_STOP';y=list(response_rows(rr,horizon=2))[0];assert x['inputs']==y['inputs'] and x['offline_reference']!=y['offline_reference'];assert not x['training_allowed'] and not x['formal_sc'];assert 'recorded_signal_hypotheses' not in x['inputs']

def test_time_aligned_resource_capacity_and_static_obstacle():
    from fractions import Fraction as Q
    from rampd_core.native_multi_actor_screen import geometry_guard_screen,aligned_geometry_guard_screen
    def seg(a,b,xlo,xhi):
        q=lambda x:[Q(x).numerator,Q(x).denominator]
        return dict(start_time_exact=q(a),end_time_exact=q(b),tube=[[xlo,xhi],[0.,0.],[0.,0.],[0.,0.],[0.,0.],[0.,0.]])
    # Two actors move along a line with time-separated use of a resource.
    # Middle interval keeps their shared boundary states outside the resource.
    cs={'a':dict(segments=[seg(0,1,0,8),seg(1,2,8,10),seg(2,3,10,12)]),'b':dict(segments=[seg(0,1,-12,-10),seg(1,2,-10,-8),seg(2,3,-8,0)])}
    g={'a':(1.,1.,0.,0.),'b':(1.,1.,0.,0.)};resources={'r':[(-1,-1),(1,-1),(1,1),(-1,1)]};guards={'r':dict(capacity=1,entry=True,stay=True,exit=True,all_directions=True,ack=True,version=1,ack_version=1)}
    old=geometry_guard_screen(cs,g,resources,guards,[]);assert 'POSSIBLE_CAPACITY_VIOLATION:r' in old['reasons']
    q=aligned_geometry_guard_screen(cs,g,resources,guards,[],duration=Q(3));assert q['status']=='CONDITIONAL_ALIGNED_GEOMETRY_ONLY' and not q['formal_sc'] and [r['may_occupy']['r'] for r in q['rows']]==[['a'],[],['b']]
    q=aligned_geometry_guard_screen(cs,g,resources,guards,[],duration=3,static_obstacles={'wall':[(7,-1),(9,-1),(9,1),(7,1)]});assert q['status']=='UNKNOWN' and 'POSSIBLE_STATIC_OBSTACLE_CONTACT:a:wall' in q['reasons']
    with pytest.raises(ValueError):aligned_geometry_guard_screen(cs,g,resources,guards,[],duration=4)

def test_rolling_anchors_keep_source_identity_and_future_outside_cutoff():
    from rampd_core.datasets.response_evidence import replay_cutoffs
    r={'scene':{'manifest':dict(current_time_index=10,timestamps=[i*.1 for i in range(91)],source_digest='x',split='training')}}
    q=list(replay_cutoffs(r,stride=10));assert [a['scene']['manifest']['current_time_index'] for a in q]==[10,20,30,40,50,60];assert all(a['scene']['manifest']['source_digest']=='x' and a['scene']['manifest']['split']=='training' and a['response_original_cutoff']==1. for a in q);assert r['scene']['manifest']['current_time_index']==10

def test_unquantified_mass_and_invalid_positive_witness():
    from rampd_core.planning_coverage import lazy_verified
    p=[dict(world_id='a',event=0,observation=0,weight=1.)];assert partial_coupled_mark_mass(p,unknown_mass=0.)['status']=='UNKNOWN_INCOMPLETE_PROPOSAL';assert partial_coupled_mark_mass(p,unknown_mass=0.,support_complete=True)['status']=='CONDITIONAL_PROPOSAL_ONLY';assert partial_coupled_mark_mass(p,unknown_mass=None)['joint'] is None
    with pytest.raises(ValueError,match='contradictory'):lazy_verified(['a'],['p'],lambda w,p:dict(verdict='PASS',margins=dict(road=1.,collision=0.),completion=1.))
    w=[dict(world_id='a',weight=1.,crossing_probability=.3,provenance='PROPOSED_WORLD_NOT_LOGGED_TRUTH')];assert mix_world_crossing(w,unknown_mass=None)['upper']==1. and mix_world_crossing(w,unknown_mass=0.)['status']=='UNKNOWN'
