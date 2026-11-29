import pytest
import torch
from rampd_core.learning.marked_transition import MarkedTransition, marked_target, marginal_time
from rampd_core.learning.start_residual import StartResidualAdapter
from rampd_core.learning.relation_context import actor_map_relations, ActorMapRelationQuery
from rampd_core.datasets.shared_resource_scenario import simulate
from rampd_core.datasets.shared_resource_labels import declared_marked_model_rows
from rampd_core.datasets.public_protocol_reference import prefix_reference,public_frame
from rampd_core.finite_commitment_reference import BranchWorld,commitment_reference
from rampd_core.finite_wait_reference import finite_criticality
from rampd_core.shared_resource_controller import sampled_polygon_occupancy

@pytest.mark.parametrize('factor',[False,True])
def test_marked_normalization(factor):
    m=MarkedTransition(8,factor=factor);x=torch.randn(2,4,5,6);mask=torch.ones(2,4,5,dtype=torch.bool);p=m(x,mask)
    assert p.shape==(2,25) and torch.allclose(p.exp().sum(-1),torch.ones(2))
    assert torch.allclose(marginal_time(p,8).exp().sum(-1),torch.ones(2))
    y=marked_target(torch.tensor([0,8]),torch.tensor([-1,2]),8);assert y.tolist()==[0,24]
    (-p[torch.arange(2),y].mean()).backward();assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
    for t,c in [(0,0),(2,-1),(9,0)]:
        with pytest.raises(ValueError):marked_target(torch.tensor([t]),torch.tensor([c]),8)

def test_start_gate_identity_prefix_and_moving():
    m=StartResidualAdapter(8,19);z=torch.randn(1,2,8);raw=torch.randn(1,2,19);speed=torch.tensor([[0.,2.]]);cv=torch.randn(1,2,5,2);p={'xy':torch.randn(1,3,2,5,2),'logits':torch.randn(1,3)}
    a,_=m(z,raw,speed,cv,p);assert torch.allclose(a['xy'],p['xy'],atol=1e-6) and torch.equal(a['logits'],p['logits'])
    with torch.no_grad():m.gate[-1].weight.fill_(.3)
    q=dict(p,xy=p['xy'].clone());q['xy'][:,:,:,3:]+=20
    a,_=m(z,raw,speed,cv,p);b,_=m(z,raw,speed,cv,q);assert torch.equal(a['xy'][:,:,:,:3],b['xy'][:,:,:,:3]);assert torch.allclose(a['xy'][:,:,1],p['xy'][:,:,1],atol=1e-6)

def test_map_closest_point_and_empty():
    h=torch.zeros(1,1,1,10);h[...,3]=1;h[...,0]=1
    m=torch.zeros(1,2,16);m[0,0,2]=100;m[0,0,8]=1;m[0,1,:4]=torch.tensor([3.,1.,4.,1.]);m[0,1,8]=1
    x=dict(history=h,map=m,actor_mask=torch.ones(1,1,dtype=torch.bool),map_mask=torch.ones(1,2,dtype=torch.bool))
    f,v=actor_map_relations(x,per_kind=1);assert v[0,0,0] and f[0,0,0,5]==0
    q=ActorMapRelationQuery(8);a=torch.randn(1,1,8);out,w=q(a,f,v);out.sum().backward();assert q.v.weight.grad.abs().sum()>0
    x['map_mask'][:]=False;f,v=actor_map_relations(x);out,w=q(a,f,v);assert not out.any() and not w.any()

def test_model_domain_gate_and_prefix_reference():
    r=simulate(seed=0);a=list(declared_marked_model_rows(r,split='training'));b=list(declared_marked_model_rows(r,split='validation'));assert len(a)==len(b)==152
    assert a[0][1]['model_training_allowed'] and not b[0][1]['model_training_allowed'];assert not a[0][1]['real_world_training_allowed'] and not any(a[0][1]['formal_heads'].values())
    p=prefix_reference([public_frame(r['frames'][0])],public_green=16,public_clear=2);assert p and p['support_count']==2 and sum(p['event'])==1
    assert prefix_reference([((999,999,999,999),'A')],public_green=16,public_clear=2) is None

def test_finite_commitment_and_coalition():
    def solve(a,b,**kw):return commitment_reference([BranchWorld('a','A',8,3,a),BranchWorld('b','B',9,3,b)],**kw)
    assert solve(3,4)['finite_viable'] and solve(3,4)['ICG_ticks']==-2
    assert not solve(6,7)['finite_viable'] and solve(6,7)['ICG_ticks']==1
    assert solve(6,7,common_travel=10)['finite_viable'];assert solve(None,None)['T_sep_unbounded'] and not solve(None,None)['finite_viable']
    q=finite_criticality((5,7,8),14,coalitions=True);assert q['formal_sc'] is False
    with pytest.raises(ValueError):sampled_polygon_occupancy([(0,0),(1,0),(1,1)],{},['a','a'])
