from fractions import Fraction as Q
import torch
import pytest
from rampd_core.continuous_corridor_reference import CorridorWorld,solve,verify,state
from rampd_core.learning.behavior_likelihood import SoftWorldBelief,MotionNoiseLikelihood
from rampd_core.learning.start_residual import ResourceConditionedStartAdapter
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.task_policy_search import verified_policy_search

def test_exact_continuous_resource_policy():
    a=CorridorWorld('early','5/2',3,0);b=CorridorWorld('late','11/2',6,2)
    assert verify(a,0)['ok'] and not verify(b,0)['ok'];assert state(8)==(16,0,0,0,0,0)
    r=solve((a,b));assert r['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY' and not r['formal_sc'];assert all(x['arrival']=='11' for x in r['replay'].values())
    assert solve((a,b),10)['status']=='UNKNOWN_NO_VERIFIED_RESTRICTED_POLICY'
    with pytest.raises(ValueError):verify(a,0.1)

def test_soft_belief_never_prunes_by_probability():
    b=SoftWorldBelief(3);p=b.update(0,torch.tensor([True,True,False]),torch.tensor([-10000.,0.,0.]));assert p[0]==0 and b.support.tolist()==[True,True,False];assert p.sum()==1
    assert b.update(1,torch.tensor([False,False,True]),torch.zeros(3)) is None
    with pytest.raises(ValueError):b.update(3,torch.ones(3,dtype=torch.bool),torch.zeros(3))
    m=MotionNoiseLikelihood();x=torch.randn(8,2);loss=-m(x,torch.randn(8)).mean();loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters())

def test_resource_start_prefix_and_mask():
    m=ResourceConditionedStartAdapter(8,19);z=torch.randn(1,2,8);raw=torch.randn(1,2,19);speed=torch.tensor([[0.,2.]]);cv=torch.randn(1,2,5,2);p={'xy':torch.randn(1,3,2,5,2),'logits':torch.randn(1,3)};head=torch.tensor([[[1.,0.],[1.,0.]]]);dt=torch.arange(1,6).float()[None]*.1;c=torch.randn(1,5,3);v=torch.ones(1,2,dtype=torch.bool);x=torch.randn(1,3,2,5,6);mask=torch.ones_like(x,dtype=torch.bool);mask[...,0]=False
    y,lp=m(z,raw,speed,cv,p,head,dt,c,v,x,mask);assert torch.equal(y['xy'],p['xy']);assert torch.allclose(lp.exp().sum(-1),torch.ones(1,2),atol=1e-6)
    with torch.no_grad():m.step[-1].weight.fill_(.2)
    y,_=m(z,raw,speed,cv,p,head,dt,c,v,x,mask);x2=x.clone();x2[:,:,:,3:]+=10;x2[~mask]=float('nan');y2,_=m(z,raw,speed,cv,p,head,dt,c,v,x2,mask);assert torch.equal(y['xy'][:,:,:,:3],y2['xy'][:,:,:,:3]);assert torch.equal(y['xy'][:,:,1],p['xy'][:,:,1]);assert torch.equal(y['logits'],p['logits'])

def test_budget_selected_is_actually_solved():
    a=Route('A','a',0,10,2,1);b=Route('B','b',0,10,2,1);c=Route('C','c',0,12,8,1)
    g=CommitmentGame([World('a',(a,c),2,'A'),World('b',(b,c),2,'B')],Task('goal',12,('A','B','C')));r=verified_policy_search(g,[0,1],budget=1);assert r['status']=='UNKNOWN_BUDGET' and r['selected']==r['iterations'][-1]['selected']==[0]

def test_protocol_marked_support_and_prefix():
    from rampd_core.learning.marked_transition import protocol_marked_log_probs,marked_prefix
    h=torch.zeros(1,3,requires_grad=True);m=torch.zeros(1,3,3,requires_grad=True);a=torch.tensor([[[False,False,False],[False,True,False],[True,True,True]]]);p=protocol_marked_log_probs(h,m,a);assert torch.allclose(p.exp().sum(-1),torch.ones(1));assert p.exp()[0,1:4].sum()==0 and p.exp()[0,5]==.5
    assert torch.allclose(marked_prefix(p,2),protocol_marked_log_probs(h[:,:2],m[:,:2],a[:,:2]));(-p[0,5]).backward();assert torch.isfinite(h.grad).all() and torch.isfinite(m.grad).all()
