import copy,sys
from pathlib import Path
import pytest
import torch
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.learning.resource_label_contract import independent_grid,option_diagnostics
from rampd_core.learning.gradient_contract import audited_step
from rampd_core.learning.supervision_objectives import Term
from rampd_core.public_frame_contract import update_declared_observation_support
from rampd_core.continuous_resource_contract import resource_specs,check_roster
from rampd_core.learning.task_world_selection import resource_event_mass
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_protocol_diversity import trace,verify


def test_grid_independent_completion_and_time_compatibility():
    def w(i,o,c):return dict(id=i,observations=['S']*7,routes={'A':[dict(resource='r1',open=o,close=c,offset=0,duration=1),dict(resource='r2',open=0,close=6,offset=1,duration=1)]})
    W=[w('a',0,2),w('b',3,5)];r=solve_resource_game(W,6)
    assert r['viability']==0 and independent_grid(W,6)==[None]*7
    p=option_diagnostics(W,6)['pair_no_common_route_start'][0]
    assert p['shared_route_id'] and not p['shared_route_and_start'] and p['first_distinct_history'] is None
    W[1]['observations'][1:] = ['b']*6
    r=solve_resource_game(W,6);assert r['viability']==1 and independent_grid(W,6)==[g['worst_completion'] for g in r['grid']]
    for start in (-1,7,.5):
        with pytest.raises(ValueError):solve_resource_game(W,6,start=start)
    with pytest.raises(ValueError):solve_resource_game(W,6,selected='a')


def test_protocol_settings_and_observation_roster():
    r=trace(81001);r[10]['inputs']['clearance']+=1
    with pytest.raises(ValueError):verify(r)
    with pytest.raises(ValueError):update_declared_observation_support('a',{'a':['S']},'S',channel_observed=True)


def test_no_supervision_skips_adamw_and_optimizer_binding():
    net=torch.nn.Linear(2,1);opt=torch.optim.AdamW(net.parameters(),lr=.1,weight_decay=.5);old=[p.clone() for p in net.parameters()]
    log=audited_step(net,opt,{'unknown':Term(None,0,'masked')},shared=list(net.parameters()))
    assert log['skipped_no_supervision'] and all(torch.equal(p,q) for p,q in zip(net.parameters(),old)) and not opt.state
    foreign=torch.nn.Linear(2,1);bad=torch.optim.AdamW(foreign.parameters())
    with pytest.raises(ValueError):audited_step(net,bad,{'unknown':Term(None,0,'masked')},shared=list(net.parameters()))


def test_resource_geometry_and_event_contract():
    road=((-2.,14.),(-3.,3.));w=dict(resource_windows=[dict(id='r1',x=[3.6,3.8],open='0',close='3'),dict(id='r2',x=[5.,5.5],open='1/2',close='4')]);assert len(resource_specs(w,road))==2
    z=copy.deepcopy(w);z['resource_windows'][1]['x']=[5.1,5.5]
    with pytest.raises(ValueError):check_roster({'a':w,'b':z},road)
    z=copy.deepcopy(w);z['resource_windows'][1]['close']=3.5
    with pytest.raises(ValueError):resource_specs(z,road)
    events={'r':dict(sampled_occupancy=[[False,True,False]],initial_occupied=[False],occupied_end=[False],never_occupied=[False],first_enter_bin=[1],first_release_bin=[2])}
    assert resource_event_mass(events,[.5],.5)['r']['released_by']==[[0.,.5],[.5,1.]]
    events['r']['first_release_bin']=[1]
    with pytest.raises(ValueError):resource_event_mass(events,[.5],.5)


def test_native_two_resource_schedule_if_library_supplied():
    import os
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('Native required')
    from rampd_core.curved_branch_reference import INITIAL,WORLDS,generate,verify_path
    from rampd_core.rolling_curve_planner import select_verified
    from probe_continuous_resource_bridge import resource_scenarios
    W=next(resource_scenarios())[2];p=((0.,0.),)*4;cert=generate(INITIAL,p)
    z=verify_path(INITIAL,cert,p,'upper',terminal=True,world_override=W['upper']);assert z['ok']
    a,b=z['possible_resource_intervals'].values();from fractions import Fraction as Q
    assert Q(a[0][1])>Q(b[0][0])
    bad=copy.deepcopy(W['upper']);bad['resource_windows'][1]['close']='3';z=verify_path(INITIAL,cert,p,'upper',terminal=True,world_override=bad);assert not z['ok'] and not z['endpoint_collision_proved']
    called=[];rank=lambda *x:called.append(x)
    res=select_verified(INITIAL,W,tuple(W),0,1,[p],max_checks=0,cell_ranker=rank);assert res['status']=='UNKNOWN' and not called
    res=select_verified(INITIAL,W,tuple(W),0,1,[p],max_integrations=1);assert res['status']=='UNKNOWN' and res['integration_calls']==1


def test_raw_resource_metrics_helper():
    from audit_real_resource_joint import score_events,aggregate
    events={'x':dict(sampled_occupancy=[[False,True,False],[False,False,False]],initial_occupied=[False,False],occupied_end=[False,False],never_occupied=[False,True],first_enter_bin=[1,0],first_release_bin=[2,0])}
    result=aggregate(score_events(events,[.75,.25],{'x':[False,True,False]}));assert result['rows']==1 and result['enter']['brier']==pytest.approx(.0625) and result['release']['brier']==pytest.approx(.0625)
