import pytest,torch,math
from rampd_core.learning.supervision_objectives import (occupancy_term,marked_term,causal_response_term,exogenous_invariance_term,viability_term,margin_bound_term,deadline_term)
from rampd_core.learning.world_context import RegionContext,ClosureHypothesis,context_only_training,FrozenPrefixLinear
from rampd_core.learning.start_residual import ResourceConditionedStartAdapter
from rampd_core.learning.public_temporal import truncate_time
from rampd_core.datasets.world_distribution import JointWorldDistribution,first_mark
from rampd_core.datasets.joint_response_reference import rollout,supervision
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.public_map_context import bind_public_lane_signals

def test_scoped_losses_unknown_and_authorization():
    p=torch.tensor([0.,float('nan'),0.],requires_grad=True);y=torch.tensor([True,False,True]);known=torch.tensor([True,False,True]);auth=torch.tensor([True,True,False]);q=occupancy_term(p,y,known,auth);assert q.denominator==1 and q.value.item()==pytest.approx(math.log(2));q.value.backward();assert p.grad.tolist()==[-.5,0,0]
    p=torch.zeros(2,4,requires_grad=True);a=torch.tensor([[False,True,False,False],[True,True,True,True]]);m=torch.ones(2,dtype=torch.bool);q=marked_term(p.log_softmax(-1),a,m,m,head='event');assert q.denominator==1;q.value.backward();assert not p.grad[1].any()
    l=torch.zeros(3,requires_grad=True);m=torch.ones(3,dtype=torch.bool);q=viability_term(l,torch.tensor([1,-1,0]),m);assert q.denominator==2;q.value.backward();assert l.grad[1]==0
    l=torch.tensor([2.,float('nan')],requires_grad=True);m=torch.tensor([True,False]);q=margin_bound_term(l,torch.tensor([1.,float('nan')]),m,m);assert q.denominator==1 and q.value==1;q.value.backward();assert l.grad[1]==0
    l=torch.tensor([2.,float('nan')],requires_grad=True);q=deadline_term(l,torch.tensor([1.,float('nan')]),torch.tensor([3.,float('nan')]),m,m,m);assert q.value==0;q.value.backward();assert l.grad.tolist()==[0.,0.]

def test_causal_zero_effect_and_mask():
    a=torch.zeros(2,2,requires_grad=True);b=torch.tensor([[1.,0.],[float('nan'),0.]],requires_grad=True);target=torch.zeros_like(a);m=torch.tensor([True,False]);q=causal_response_term(a,b,target,target,m,m);assert q.denominator==1 and q.value==1;q.value.backward();assert b.grad[1].eq(0).all()
    x=torch.tensor([[0.,-torch.inf],[0.,-torch.inf]],requires_grad=True);q=exogenous_invariance_term(x,x,m);assert q.value==0 and q.denominator==1;q.value.backward();assert torch.isfinite(x.grad).all()

def test_frozen_columns_optimizer_keeps_old_weights():
    torch.manual_seed(1);a=ResourceConditionedStartAdapter(8,19);layer=a.step[0];n=layer.in_features-12
    with torch.no_grad():layer.weight[:,n:].zero_()
    x=torch.randn(6,layer.in_features);before=layer(x).detach();context_only_training(a);assert isinstance(a.step[0],FrozenPrefixLinear);assert torch.allclose(before,a.step[0](x),atol=1e-6)
    old={k:v.detach().clone() for k,v in a.named_parameters() if not v.requires_grad};w=a.step[0].extra.weight.detach().clone();opt=torch.optim.AdamW([p for p in a.parameters() if p.requires_grad],lr=.01,weight_decay=.1);loss=a.step[0](x).square().mean();loss.backward();opt.step();assert all(torch.equal(v,dict(a.named_parameters())[k]) for k,v in old.items()) and not torch.equal(w,a.step[0].extra.weight)

def test_region_clocks_and_aware_world_separation():
    a=RegionContext(scene_id='s',actor_ids=('e','a'),cutoff=1.,polygon=[(0,-1),(3,-1),(3,1),(0,1)],worlds=[ClosureHypothesis('early',.1,.4,0),ClosureHypothesis('late',.1,.4,.2)],heading=torch.tensor([[[1.,0.],[1.,0.]]]),actor_mask=torch.ones(1,2,dtype=torch.bool),dimensions=torch.tensor([[[2.,1.],[2.,1.]]]))
    p=torch.tensor([[[[-4.,0.],[-1.,0.]],[[-4.,0.],[-1.,0.]]]]);v=torch.zeros_like(p)
    for h in range(5):
        req=dict(scene_id='s',actor_ids=('e','a'),world_ids=('early','late'),cutoff=1.,step=h,interval_start_s=1+h/10);_,z,mask=a(req,p,v);assert mask[...,2].all();assert z[0,0,1,2]==1
        if h==1:assert z[0,0,0,4]==1 and z[0,1,0,4]==0
        if h==4:assert not z[...,4].any()
    with pytest.raises(ValueError):a(req,p,v)

def test_exact_path_not_self_authorized_and_split():
    r=rollout(family=0,wait=0,ack=1,release=(0,2,0,1),reaction=(0,1,2,3),steps=12)
    with pytest.raises(ValueError):list(supervision(r,'validation'))
    with pytest.raises(ValueError):first_mark(r['frames'],0,4,'typo')
    r['frames'][0]['state']['e']+=1;r['digest']=canonical_digest({k:v for k,v in r.items() if k!='digest'})
    with pytest.raises(ValueError):JointWorldDistribution([r])

def test_unmarked_structural_zero_gradient():
    a=torch.tensor([[0.,1.]],requires_grad=True);lp=torch.cat((torch.full((1,1),-torch.inf),a.log_softmax(-1),torch.full((1,1),-torch.inf)),-1);q=truncate_time(lp,2);assert q[0,0].isneginf();(-q[0,1]).backward();assert torch.isfinite(a.grad).all()

def test_map_source_binding():
    side=dict(scenario_id='s',source_digest='rawA',static_map_digest='map',source_map_sha256=None,cutoff=1,actors=[dict(lane_hypotheses=[dict(lane_id='x')])]);side['digest']=canonical_digest(side)
    obs=dict(scenario_id='s',source_digest='rawB',static_map_digest='map',lane_id='x',channel='RECEIVED_REPORT',state='GREEN',evidence_time=.8,available_at=.9)
    with pytest.raises(ValueError):bind_public_lane_signals(side,[obs])
    q=bind_public_lane_signals(side,[dict(obs,source_digest='rawA')]);assert q['actors'][0]['lane_hypotheses'][0]['public_signal'] is None
