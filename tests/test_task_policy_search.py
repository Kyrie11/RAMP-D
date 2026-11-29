from fractions import Fraction as Q
import pytest
import torch
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.task_policy_search import continuation_signature,verified_policy_search,root_teacher
from rampd_core.datasets.protocol_belief import PrefixBelief,declared_hypotheses
from rampd_core.datasets.public_protocol_reference import public_frame
from rampd_core.learning.partial_supervision import interval_violation,viability_binary_loss
from rampd_core.learning.public_temporal import truncate_time


def game():
    a=Route('A','left',0,8,3,1);b=Route('B','right',0,9,3,1);c=Route('C','detour',0,12,9,1)
    return CommitmentGame([World('a',(a,c),3,'A'),World('b',(b,c),3,'B'),World('c',(b,c),4,'B')],Task('goal',12,('A','B','C')))

def test_root_coverage_not_future_and_full_replay():
    g=game();target,evidence=root_teacher(g);assert len(target)==3
    assert continuation_signature(g)['mismatch']==0
    cover=tuple(next(i for i,w in enumerate(g.worlds) if w.name==n) for n in evidence['minimum_root_constraint_covers'][0]);assert continuation_signature(g,cover)['mismatch']>0
    r=verified_policy_search(g,[0,1,2]);assert r['status']=='VERIFIED_FINITE_POLICY';assert all(v['accepted'] for v in r['replay'].values());assert not r['formal_sc']
    assert verified_policy_search(g,[0,1,2],budget=1)['status']=='UNKNOWN_BUDGET'

def test_exact_belief_prefix_and_unknown():
    r=declared_hypotheses(0,ego_wait_ticks=0,ack_support=(1,),initial_support=(0,8),release_support=((0,0,0,0),));b=PrefixBelief(r)
    assert b.update(public_frame(r[0]['frames'][0]))==2
    p=b.predict();assert sum(v>0 for v in p['event'])==2;assert sum(p['event'])==pytest.approx(1)
    assert b.update(('impossible',))==0;assert b.predict() is None

def test_partial_losses_mask_unknown():
    p=torch.tensor([0.,3.,float('nan')],requires_grad=True);lo=torch.tensor([1.,0.,float('nan')]);hi=torch.tensor([2.,2.,float('nan')]);m=torch.tensor([True,True,False]);loss=interval_violation(p,lo,hi,m,m);assert loss.item()==1;loss.backward();assert p.grad.tolist()==[-1.,1.,0.]
    l=torch.zeros(3,requires_grad=True);loss=viability_binary_loss(l,torch.tensor([1,0,-1]),torch.tensor([True,False,True]));loss.backward();assert l.grad.tolist()==[-.5,0,0]
    assert viability_binary_loss(l,torch.tensor([-1,-1,-1]),m) is None
    with pytest.raises(ValueError):truncate_time(torch.zeros(4),2)

def test_public_signal_bound_and_not_permission():
    from rampd_core.datasets.public_map_context import bind_public_lane_signals
    side={'scenario_id':'s','source_map_sha256':'m','cutoff':1,'actors':[{'lane_hypotheses':[{'lane_id':'x'}]}]}
    obs={'scenario_id':'s','source_map_sha256':'m','lane_id':'x','channel':'DIRECT_OBSERVATION','state':'GREEN','evidence_time':'0.8','available_at':'0.9'}
    p=bind_public_lane_signals(side,[obs]);c=p['actors'][0]['lane_hypotheses'][0];assert c['public_signal'] is None and not c['public_signal_evidence'][0]['is_permission_certificate']
    with pytest.raises(ValueError):bind_public_lane_signals(side,[dict(obs,available_at='1.1')])
