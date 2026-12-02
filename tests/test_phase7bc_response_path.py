import copy,math,json,sys
from pathlib import Path
import pytest
import torch
from rampd_core.datasets.response_path import condition_sample,condition_age,rows_v3,tighten_sample_support,signal_sample
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.datasets.occupancy_review import sampled_count_bounds
from rampd_core.learning.reversible_response import ReversibleResponse,ConditionAgeResponse,mix_path_mass
from rampd_core.datasets.world_distribution import partial_coupled_mark_mass
from rampd_core.learning.response_hazard import mix_world_crossing
from rampd_core.planning_coverage import minimum_cover,signature,lazy_verified

def st(x,t=0,v=0.,y=0.,valid=True):return dict(x=x,y=y,vx=v,vy=0.,valid=valid,heading=0.,length=4.,width=2.,timestamp=t,observed=t<=1.)

def record(sid='sample',split='training'):
    ts=[j/10 for j in range(41)];lane=dict(kind='lane',feature_id='L',vertices=[dict(x=-20.,y=0.),dict(x=30.,y=0.)],successors=[],predecessors=[],attributes={});cross=dict(kind='crosswalk',feature_id='X',vertices=[dict(x=x,y=y) for x,y in [(8,-2),(10,-2),(10,2),(8,2)]],attributes={})
    actor=[st(0.,t) for t in ts];leader=[st(8.+(1. if 15<=j<=25 else 0.),t) for j,t in enumerate(ts)];actor[20]=st(0.,2.,valid=False);actor[30]=st(1.,3.);leader[26]=st(8.,2.6,valid=False)
    return dict(scene=dict(manifest=dict(scenario_id=sid,coordinate_frame='world',source_digest=sid+'d',split=split,current_time_index=10,timestamps=ts),tracks=[dict(track_id='E',is_sdc=True,category='vehicle',states=[st(-10.,t) for t in ts]),dict(track_id='A',is_sdc=False,category='vehicle',states=actor),dict(track_id='B',is_sdc=False,category='vehicle',states=leader)],map_context=dict(scenario_id=sid,coordinate_frame='world',source_map_sha256='m',primitives=[lane,cross],signals=[dict(timestep=j,timestamp_s=t,lane_id='L',state='LANE_STATE_GO' if 15<=j<=25 else 'LANE_STATE_STOP') for j,t in enumerate(ts)])))

def test_reversible_gap_and_signal():
    a=st(0);assert condition_sample(a,st(5),1)['opening_proxy'] is False;assert condition_sample(a,st(6),1)['opening_proxy'] is True;assert condition_sample(a,st(6,y=4),1)['opening_proxy'] is None;assert condition_sample(a,st(6,valid=False),1) is None
    assert condition_age([False,True,True,None,True,False])==[0,1,2,0,1,0];assert signal_sample('LANE_STATE_CAUTION') is None

def test_v3_sampled_replay_and_future_mutation():
    r=record();a=next(x for x in rows_v3(r) if x['actor_id']=='A');ref=a['offline_reference'];assert ref['targets']['first_sampled_start']==first_sample_support(ref['displacement_hits']);assert ref['leader_paths'][0]['samples'][5]['opening_proxy'] is True;assert ref['leader_paths'][0]['samples'][16] is None;assert ref['leader_paths'][0]['samples'][17]['opening_proxy'] is False
    assert ref['signal_paths'][0]['samples'][5] is True and ref['signal_paths'][0]['samples'][17] is False
    q=copy.deepcopy(r);q['scene']['tracks'][2]['states'][15]['x']=100.;q['scene']['tracks'][1]['states'][30]['x']=0.;b=next(x for x in rows_v3(q) if x['actor_id']=='A');assert a['inputs']==b['inputs'] and a['offline_reference']!=b['offline_reference'];assert not a['training_allowed']

def test_lipschitz_tightening_not_default():
    v=[False,None,False];d=[.1,None,.1];t=[0,.1,.2];assert tighten_sample_support(v,d,t)==first_sample_support(v);assert tighten_sample_support(v,d,t,verified_speed_cap=1)['allowed']==[True,False,False,False];assert tighten_sample_support([True,None,True],[.8,None,.8],t,verified_speed_cap=1)['allowed']==[False,True,False,False]
    with pytest.raises(ValueError):tighten_sample_support([False,True],[.1,2.],[0,.1],verified_speed_cap=1)

def test_causal_gru_no_hard_gate_and_mix():
    torch.manual_seed(7);m=ReversibleResponse(3,2);x=torch.zeros(2,3);d=torch.zeros(2,5,2);z=m(x,d);assert torch.allclose(z[0],z[1]);# make residual active for meaningful causality test
    torch.nn.init.ones_(m.residual.weight);z=m(x,d);d[0,3:]=10.;w=m(x,d);assert torch.equal(z[0,:3],w[0,:3]);assert not torch.equal(z[0,3:],w[0,3:]);assert (w.sigmoid()>0).all()
    h=torch.tensor([[[0.,0.],[2.,-2.]]]);mass,l,u=mix_path_mass(h,torch.tensor([[.3,.4]]),torch.tensor([.3]));assert float(mass.sum())==pytest.approx(.7);assert float(u-l)==pytest.approx(.3)
    with pytest.raises(ValueError):mix_path_mass(h,torch.tensor([[.5,.8]]),torch.tensor([0.]))

def test_residual_exact_init():
    m=ConditionAgeResponse([.2,.6],3);assert torch.allclose(m(torch.randn(2,3),torch.tensor([0,1])).sigmoid(),torch.tensor([.2,.6]))

def test_unknown_mass_cannot_hide_invalid_sum():
    p=[dict(world_id=x,event=0,observation=0,weight=.7) for x in ('a','b')];w=[dict(world_id=x,weight=.7,crossing_probability=.2,provenance='PROPOSED_WORLD_NOT_LOGGED_TRUTH') for x in ('a','b')]
    with pytest.raises(ValueError):partial_coupled_mark_mass(p,unknown_mass=None)
    with pytest.raises(ValueError):mix_world_crossing(w,unknown_mass=None)

def test_sampled_capacity_unknown_and_no_time_union():
    c={'a':[True,False,None],'b':[False,True,False]};r=sampled_count_bounds(c);assert [x['lower'] for x in r['samples']]==[1,1,0];assert all(x['all_actor_upper'] is None for x in r['samples']);assert sampled_count_bounds(c,roster_complete=True,demand={'a':2,'b':1})['samples'][2]['all_actor_upper']==2

def test_favorable_history_not_discarded_and_invalid_cell():
    cell=lambda v:dict(verdict=v,margin=1 if v=='PASS' else None,completion=3 if v=='PASS' else None)
    r={'a':dict(history=['silence','good'],policies={'p':cell('PASS')}),'b':dict(history=['silence','bad'],policies={'p':cell('FAIL')}),'c':dict(history=['silence','good'],policies={'p':cell('PASS')})};s=minimum_cover(r);assert 'b' in s['selected'] and ({'a','c'}&set(s['selected']));assert len(s['selected'])==2
    r['a']['policies']['p']['completion']=-1
    with pytest.raises(ValueError):signature(r,r.keys())

def test_v3_plot_and_encoder(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from export_response_contract_sample import write_sample
    from audit_response_path import encode
    r=record();a=next(x for x in rows_v3(r) if x['actor_id']=='A');write_sample(a,r,tmp_path/'scene.png');assert (tmp_path/'scene.png').stat().st_size>1000;x,d,s,y,m=encode(a);assert len(x)==25 and d.shape==(30,36);assert d[5,5]==1 and d[17,5]==0
