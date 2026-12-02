import math
import numpy as np
import pytest
import torch
from rampd_core.learning.response_world_proposal import Actor,Action,advance,partition_actions,rollout,static_features,leader_features
from rampd_core.learning.response_distribution_review import paired_brier_delta_bounds
from rampd_core.learning.planning_evidence import finite_policy_targets,finite_deferral_bounds,witness_bag_loss,verified_pair_loss,coalition_coverage_loss


def test_kinematic_stop_arc_and_mass_partition():
    s=Actor(0,0,0,.1);r=advance(s,Action(-2));assert r.x==pytest.approx(.0025) and r.v==0
    s=Actor(0,0,0,2);r=advance(s,Action(0,.1));assert r.heading==pytest.approx(.02) and r.x==pytest.approx(math.sin(.02)/.1)
    anchor=Actor(0,0,0,0);ops,missing=partition_actions(anchor,anchor,(Action(0),Action(2)),first_hit=False,probability=.3)
    assert sum(p for _,_,p in ops)==pytest.approx(.7) and missing==.3 and not any(hit for _,hit,_ in ops)
    # At a near-threshold state, both classes are represented.
    s=Actor(.45,0,0,.4);ops,missing=partition_actions(s,anchor,(Action(0),Action(4)),first_hit=False,probability=.3)
    assert missing==0 and sum(p for _,hit,p in ops if hit)==pytest.approx(.3)
    ops,missing=partition_actions(s,anchor,(Action(0),Action(4)),first_hit=True,probability=.3);assert missing==0 and all(hit for _,hit,_ in ops)


def test_world_mass_event_order_and_illegal_occupancy():
    from shapely.geometry import box
    class Model:
        def probabilities(self,x,d):return [.1]*len(x)
    initial={'ego':Actor(-9,-5,0,0),'A':Actor(0,0,0,0),'B':Actor(-6,0,0,0)}
    hist=dict(speed_mps=0.,stationary_age_lower_s=2.,age_left_censored=True,accel_proxy_mps2=0.,history_motion_m=0.)
    inputs={'B':dict(history=hist,leader_candidates=[dict(actor_id='A',projected_gap_m=1.5,history=hist,relative_speed_mps=0.,shared_lane_hypotheses=['L'])],lane_hypotheses=['L'],leader_candidates_truncated=False,lane_candidates_truncated=False)}
    a={'A':(Action(2),),'B':(Action(0),Action(2))};kw=dict(resource=box(-2,-2,2,2),external_tick=0,receipt_delay=1,beam=2)
    r=rollout(initial,inputs,a,[Action(0)]*4,Model(),**kw)
    for z in r['steps']:assert z['represented']+z['incompatible_action_mass']+z['beam_residual']==pytest.approx(1)
    assert r['paths'][0]['trace'][0]['rule']=='CLOSED' and r['paths'][0]['trace'][0]['observation']=='OPEN' and r['paths'][0]['trace'][0]['occupancy']['A']
    assert r['paths'][0]['trace'][1]['observation']=='CLOSED';assert not r['formal_sc']
    q=rollout(initial,inputs,a,[Action(0)]*4,Model(),**kw,particles=10);assert q['mass_scope'].startswith('MONTE_CARLO') and q['steps'][-1]['beam_residual']==0
    p=rollout(initial,inputs,{'A':(Action(2),),'B':(Action(0),)},[Action(0)]*4,Model(),**kw,score_only=True);assert p['unknown_mass'] is None and p['response_nll']['B']==pytest.approx(-4*math.log(.9))


def test_paired_brier_bounds_share_unknown_label():
    a=np.array([[True,True],[False,True]],dtype=bool);p=np.array([[.2,.8],[.2,.8]]);q=np.array([[.3,.7],[.3,.7]])
    r=paired_brier_delta_bounds(p,q,a)['time'][-1];assert r['lower']==pytest.approx(-.05) and r['upper']==pytest.approx(.05) and r['known_delta']==pytest.approx(-.05)
    r=paired_brier_delta_bounds(p,p,a)['time'][-1];assert r['lower']==r['upper']==0


def test_policy_viability_requires_common_witness_and_complete_negative():
    def cell(v):return dict(verdict=v,margin=1 if v=='PASS' else None,completion=3 if v=='PASS' else None)
    rows={'a':dict(history=['same'],policies={'p':cell('PASS'),'q':cell('FAIL')}),'b':dict(history=['same'],policies={'p':cell('FAIL'),'q':cell('PASS')})}
    assert finite_policy_targets(rows)['viability']==-1
    assert finite_policy_targets(rows,complete_policy_class=True)['viability']==0
    rows['b']['policies']['p']=cell('PASS');assert finite_policy_targets(rows)['viability']==1


def test_deferral_bounds_keep_unknown_later_cells():
    cells=[dict(lo=0,hi=1,verdict='PASS',witness=.5),dict(lo=1,hi=2,verdict='UNKNOWN'),dict(lo=2,hi=3,verdict='FAIL')]
    assert finite_deferral_bounds(cells)['upper'] is None
    r=finite_deferral_bounds(cells,complete_time_partition=True);assert r['lower']==.5 and r['upper']==2
    with pytest.raises(ValueError):finite_deferral_bounds([cells[0],cells[2]],complete_time_partition=True)


def test_weak_witness_and_coalition_gradients():
    x=torch.zeros(3,1,requires_grad=True);w=torch.tensor([[True],[True],[False]])
    loss,n=witness_bag_loss(x,w,torch.tensor([True]));loss.backward();assert n==1 and x.grad[2]==0 and (x.grad[:2]<0).all()
    x.grad.zero_();loss,n=verified_pair_loss(x,w,torch.tensor([[False],[False],[True]]));loss.backward();assert n==2 and x.grad[2]>0
    z=torch.zeros(3,requires_grad=True);q=coalition_coverage_loss(z,[(0,1)],budget_weight=0.);q.backward();assert (z.grad[:2]<0).all() and z.grad[2]==0
    assert coalition_coverage_loss(torch.tensor([10.,-10.,10.]),[(0,1)],budget_weight=0)>coalition_coverage_loss(torch.tensor([10.,10.,-10.]),[(0,1)],budget_weight=0)


def test_lineage_firewall(tmp_path):
    import sys,json,hashlib
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from audit_manifest_lineage import audit
    from rampd_core.datasets.split_manifest import SCHEMA
    def rec(i,s,j):return dict(split=s,scenario_id=i,record_sha256=hashlib.sha256(i.encode()).hexdigest(),shard=s+'/a.tfrecord',record_index=j)
    def write(name,rows):
        p=tmp_path/name;p.write_text(json.dumps(dict(schema=SCHEMA,scope='BOUNDED_OFFICIAL_DIRECTORY_PILOT',root=str(tmp_path),records=rows)));return p
    a=rec('a','training',0);b=rec('b','validation',0);c=rec('c','validation',1);old=write('old',[a,b]);new=write('new',[a,c]);assert audit(new,[old])['reused_training']==1
    with pytest.raises(ValueError):audit(old,[old])


def test_trajectory_response_mass_preserves_joint_modes_and_unknown():
    from rampd_core.learning.trajectory_response_mass import trajectory_first_hit_mass,allowed_mass_range
    # Mode 0: both actors cross at sample 1. Mode 1: neither crosses.
    xy=torch.tensor([[[[[.6,0.],[.7,0.]],[[.6,0.],[.7,0.]]],[[[0.,0.],[.1,0.]],[[0.,0.],[.1,0.]]]]])
    anchor=torch.zeros(1,2,2);w=torch.tensor([[.4,.3]],requires_grad=True);res=torch.tensor([.3])
    r=trajectory_first_hit_mass(xy,anchor,w,res);assert r['hit_bins'].tolist()==[[[1,1],[0,0]]];assert torch.allclose(r['mass'],torch.tensor([[[.3,.4,0.],[.3,.4,0.]]]))
    assert torch.allclose(r['horizon_lower'],torch.tensor([[.4,.4]])) and torch.allclose(r['horizon_upper'],torch.tensor([[.7,.7]]))
    allowed=torch.tensor([[[False,True,False],[True,True,True]]]);a=allowed_mass_range(r['mass'],allowed,res);assert torch.allclose(a['lower'],torch.tensor([[.4,1.]]));assert torch.allclose(a['upper'],torch.tensor([[.7,1.]]));a['lower'][0,0].backward();assert w.grad.tolist()==[[1.,0.]]
