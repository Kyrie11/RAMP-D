import itertools,sys,copy,math,time
from pathlib import Path
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.resource_episode_memory import ResourceEpisodeMemory,reentry_mass_bounds
from rampd_core.learning.stale_anchor_adapter import StaleAnchorAdapter,mask_cached_history
from rampd_core.learning.rea_encoder import current_anchor
from rampd_core.actuator_measurement_contract import startup_diagnostics

def test_cross_window_exact_all_completions():
    key=('actor','r');choices=(False,True,None)
    for bits in itertools.product(choices,repeat=5):
        mem=ResourceEpisodeMemory()
        for i,b in enumerate(bits[:3]):mem.update(key,i,b)
        future=bits[2:];want=set()
        for z in itertools.product((False,True),repeat=5):
            if any(a is not None and a!=b for a,b in zip(bits,z)):continue
            exit_seen=False;k=0
            for j in range(1,len(z)):
                if j>2 and exit_seen and not z[j-1] and z[j] and not k:k=j-2
                exit_seen|=z[j-1] and not z[j]
            want.add(k)
        assert mem.forecast(key,future)==sorted(want)
    mem=ResourceEpisodeMemory();mem.update(key,0,True);mem.update(key,1,False)
    assert reentry_mass_bounds(mem,key,[[False,True],[False,False]],[.4,.5],.1)==[.4,.5]
    with pytest.raises(ValueError,match='UNKNOWN'):mem.update(key,3,True)
    with pytest.raises(ValueError,match='anchor'):mem.forecast(key,[True,True])

def test_adapter_normal_exact_and_stale_mask():
    h=torch.zeros(1,2,11,10);h[...,3]=1;h[...,4]=2;h[...,6:8]=2;h[...,8]=torch.arange(-10,1)/10;h[...,9]=1;h[...,0]=h[...,8]*2
    x=dict(history=h,actor_mask=torch.ones(1,2,dtype=torch.bool));a=StaleAnchorAdapter();assert a(x) is x
    z=mask_cached_history(x,5);assert z['anchor_is_estimate'].tolist()==[[False,True]];assert z['history'][0,1,6:,9].sum()==0;assert torch.equal(z['history'][0,0],h[0,0]);assert torch.allclose(current_anchor(z)[0,1,:2],h[0,1,-1,:2]);assert torch.equal(current_anchor(a(z)),current_anchor(z))
    with torch.no_grad():a.net[-1].bias.fill_(1.)
    q=a(z);assert torch.equal(q['history'],z['history']);assert torch.equal(current_anchor(q)[0,0],h[0,0,-1]);assert not torch.equal(current_anchor(q)[0,1],current_anchor(z)[0,1]);assert q['anchor_state'][0,1,9]==0
    with pytest.raises(ValueError):mask_cached_history(x,15)

def test_startup_readback_not_causal_claim():
    r=startup_diagnostics([{},dict(control_readback=dict(gear=0,throttle=.2,brake=0.))]);assert r['neutral_readbacks']==1 and r['forward_gear_readbacks']==0 and r['peak_throttle']==.2

def test_native_cycle_contract_budget_and_bound_clock():
    import os
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('Native required')
    from rampd_core.multistage_resource_planner import ResourceExecution,search_with_refinement,verify_candidate
    from rampd_core.curved_branch_reference import INITIAL,obstacle_box
    from rampd_core.actuator_measurement_contract import sample_conformance
    from probe_multistage_velocity_planner import task_and_bank
    from replay_curved_execution import plant
    t,bank=task_and_bank();s=tuple(t['worlds']);r=search_with_refinement(t,INITIAL,s,0,bank,max_checks=0,soft_seconds=1.);assert r['checks']==0 and r['policy'] is None
    r=search_with_refinement(t,INITIAL,s,0,bank,deadline_monotonic=time.perf_counter()-1);assert r['policy'] is None and r['checks']==0
    e=ResourceExecution(t,INITIAL,[0.,0.,0.,2.,0.,0.]);r=e.plan(bank);assert r['policy'];c=r['certificate'];d=sample_conformance(c,[0.,0.,0.,2.,1e3,0.],0.,1,True);assert not d['diagnostic_pass'] and not d['instantaneous_acceleration_verified']
    end,_=plant(e.point,r['control'],(0.,0.),c);e.observe(1,end,'SILENCE');assert e.prior
    a=dict(id='ego',actor=dict(id='ego',state=[0.,0.,0.,0.,0.,4.,2.]),source_time_s=101.,received_time_s=101.);o=dict(id='other',actor=dict(id='other',state=[40.,0.,0.,0.,0.,4.,2.]),source_time_s=101.,received_time_s=101.)
    kw=dict(cutoff=101.,mission_start=100.,roster=['ego','other'],roster_complete=True,ego_id='ego',frame='DECLARED_TASK_LOCAL_METRES');b={'other':dict(center_speed_cap_mps=.25,measurement_radius_m=.05,dimensions_upper_m=[4.,2.,2.],basis='DECLARED')};z=e.refresh_public_support([a,o],b,**kw);assert not e.prior and z['task']['public_support_binding']['valid_from_offset']==1;ob=z['task']['worlds']['0']['obstacles'][0];assert obstacle_box(ob,1,1)==tuple(tuple(v) for v in ob['obstacle'])
    assert obstacle_box(ob,2,2)[0][0]<ob['obstacle'][0][0]
    with pytest.raises(ValueError,match='past offset'):verify_candidate(z['task'],INITIAL,r['policy']['0']['path'],r['policy']['0']['certificates'],'0')
    kw['roster_complete']=False;e.refresh_public_support([a,o],b,**kw);assert e.plan([p[1:] for p in bank])['status']=='UNKNOWN_PUBLIC_SUPPORT'
