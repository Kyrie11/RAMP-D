import copy
import pytest
import torch
from rampd_core.learning.public_temporal import PublicTemporal,FrozenTimeMark,hazard_log_probs,truncate_time
from rampd_core.learning.relation_context import RelationPilot,PublicRelationAdapter,bind_public_actor_sources
from rampd_core.learning.marked_transition import marginal_time,ProgressIntervalOccupancy
from rampd_core.learning.start_residual import StartTimeResidualAdapter,start_time_target
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.datasets.shared_resource_scenario import simulate,audit
from rampd_core.datasets.shared_resource_labels import declared_marked_model_rows
from rampd_core.datasets.public_protocol_reference import prefix_reference,public_frame
from rampd_core.datasets.public_map_context import closest_segment
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame

@pytest.fixture(autouse=True,scope='module')
def threads():
    prev=torch.get_num_threads();torch.set_num_threads(1);yield;torch.set_num_threads(prev)

@pytest.mark.parametrize('variant',['instant','gru','attention'])
def test_temporal_padding_and_mask(variant):
    m=PublicTemporal(variant,history=4);x=torch.randn(2,4,4,5,6);a=torch.ones(2,4,4,5,dtype=torch.bool);v=torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool)
    y=m(x,a,v);q=x.clone();q[~v]=float('nan');aa=a.clone();aa[~v]=False
    assert torch.equal(y,m(q,aa,v));y.sum().backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    with pytest.raises(ValueError):m(x,a,torch.tensor([[1,0,1,0],[1,1,1,0]],dtype=torch.bool))

def test_hazard_prefix_and_frozen_mark():
    l=torch.randn(3,8);p=hazard_log_probs(l);assert torch.allclose(p.exp().sum(-1),torch.ones(3));assert torch.allclose(truncate_time(p,4),hazard_log_probs(l[:,:4]),atol=1e-6)
    t=RelationPilot(8,'event','gated');m=FrozenTimeMark(t);x=torch.randn(2,4,5,6);a=torch.ones(2,4,5,dtype=torch.bool);q=m(x,a);assert torch.allclose(marginal_time(q,8),t(x,a)[0],atol=2e-6);(-q[:,1].mean()).backward();assert all(p.grad is None for p in t.parameters());assert any(p.grad is not None for p in m.readout.parameters())

def test_start_time_prefix_identity_and_mask():
    m=StartTimeResidualAdapter(8,19);z=torch.randn(1,2,8);raw=torch.randn(1,2,19);speed=torch.tensor([[0.,2.]]);cv=torch.randn(1,2,5,2);p={'xy':torch.randn(1,3,2,5,2),'logits':torch.randn(1,3)};head=torch.tensor([[[1.,0.],[1.,0.]]]);dt=torch.arange(1,6).float()[None]*.1;candidate=torch.randn(1,5,3);vehicle=torch.ones(1,2,dtype=torch.bool)
    out,lp=m(z,raw,speed,cv,p,head,dt,candidate,vehicle);assert torch.equal(out['xy'],p['xy']);assert torch.equal(out['logits'],p['logits']);assert torch.allclose(lp.exp().sum(-1),torch.ones(1,2),atol=1e-6)
    with torch.no_grad():m.step[-1].weight.fill_(.2)
    out,_=m(z,raw,speed,cv,p,head,dt,candidate,vehicle);q=dict(p,xy=p['xy'].clone());q['xy'][:,:,:,3:]+=20;c=candidate.clone();c[:,3:]+=10
    other,_=m(z,raw,speed,cv,q,head,dt,c,vehicle);assert torch.equal(out['xy'][:,:,:,:3],other['xy'][:,:,:,:3]);assert torch.equal(out['xy'][:,:,1],p['xy'][:,:,1])
    t,ok=start_time_target(torch.zeros(1,1,2),torch.tensor([[[[0.,0.],[.5,0.],[1.,0.]]]]),torch.ones(1,1,3,dtype=torch.bool),torch.ones(1,1,dtype=torch.bool));assert t.item()==2 and ok.item()

def test_relation_id_binding_and_causal_mode_prior():
    src={'scene_id':'s','cutoff':'1.0','domain':'PUBLIC_OBSERVED','actor_ids':['b','a'],'values':torch.tensor([[2.,0.],[1.,0.]]),'available':torch.tensor([True,True])};x,m=bind_public_actor_sources('s','1',['a','b'],{'map':src},d=2);assert x[:,1,0].tolist()==[1.,2.] and m[:,1].all() and not m[:,2].any()
    with pytest.raises(ValueError):bind_public_actor_sources('s','1',['a','b'],{'map':dict(src,cutoff='2')},d=2)
    with pytest.raises(ValueError):bind_public_actor_sources('s','1',['a','b'],{'map':dict(src,domain='HIDDEN_ACTUAL')},d=2)
    with pytest.raises(ValueError):FactualJointModel(query_modes=True).require_prefix_consistent_mode_prior()

def test_ack_ambiguity_and_gate():
    a=simulate(seed=0,initial_ack_delay_ticks=0);b=simulate(seed=0,initial_ack_delay_ticks=8);assert audit(a)['ok'] and audit(b)['ok'];assert public_frame(a['frames'][0])==public_frame(b['frames'][0]);r=prefix_reference([public_frame(a['frames'][0])],public_green=16,public_clear=2,initial_ack_support=(0,8));assert r['support_count']==4 and sum(x>0 for x in r['event'])>1
    rows=list(declared_marked_model_rows(b,split='training'));assert rows[0][1]['model_training_allowed'] and not any(rows[0][1]['formal_heads'].values())

def test_interval_probability():
    m=ProgressIntervalOccupancy(8);x=torch.randn(2,4,5,6);a=torch.ones(2,4,5,dtype=torch.bool);loc,scale,l=m(x,a);p=torch.sigmoid((20-loc)/scale)-torch.sigmoid((-8-loc)/scale);assert torch.allclose(l.sigmoid(),p,atol=1e-6);assert torch.isfinite(l).all();l.mean().backward();assert torch.isfinite(m.scale.grad).all()

def test_closest_segment():
    assert closest_segment((0,0),(-1,0),(100,0))[0]==0

def test_task_full_support_coalitions_and_exact_clocks():
    A=Route('A','left',0,'8.25',3,1);B=Route('B','right',0,'9.25',3,1);C=Route('COMMON','detour',0,12,9,1);task=Task('goal',12,('A','B','COMMON'))
    g=CommitmentGame([World('a',(A,), '3.25','A'),World('b',(B,), '3.25','B')],task);r=g.solve();assert r['viable'] and all(v['accepted'] for v in r['replay'].values());assert r['root_actions']=={"('SILENCE',)":['WAIT']};assert not g.replay(1,next(iter(g.solve((0,))['policies'].values())))['accepted']
    g=CommitmentGame([World('a',(A,), '6.25','A'),World('b',(B,), '6.25','B')],task);assert not g.solve()['viable'];assert g.criticality()['minimal_blocking_coalitions']['WAIT']==[['a','b']]
    g=CommitmentGame([World('n',(A,B,C)),World('x',(B,C)),World('y',(B,C)),World('z',(A,C))],task);r=g.criticality();assert r['minimum_root_constraint_covers']==[['x','z'],['y','z']];assert g.solve()['viable']
    with pytest.raises(ValueError):Route('A','left',0,8.25,3,1)

def test_partial_critical_recall_and_icg_unknown():
    from rampd_core.task_evaluation_metrics import critical_mode_recall,icg_sign_metrics
    q=critical_mode_recall(['a'],['a'],['a','b','c']);assert q['discovered_recall']==1 and q['CMR'] is None and q['CMR_lower_bound']==pytest.approx(1/3)
    q=icg_sign_metrics({'a':'POSITIVE','b':'NONPOSITIVE','c':'UNKNOWN'},{'a':'POSITIVE','b':'UNKNOWN','c':'POSITIVE'});assert q['ICGAcc']==1 and q['resolution_coverage']==.5

def test_offline_proxy_not_online_source():
    src={'scene_id':'s','cutoff':'1','domain':'OFFLINE_CURRENT_LOG_PROXY','actor_ids':['a'],'values':torch.ones(1,2),'available':torch.ones(1,dtype=torch.bool)}
    with pytest.raises(ValueError):bind_public_actor_sources('s','1',['a'],{'map':src},d=2)
    assert bind_public_actor_sources('s','1',['a'],{'map':src},d=2,offline=True)[1][0,1]

def test_affine_margin_between_samples():
    from rampd_core.affine_margin_teacher import affine_separating_margin
    from fractions import Fraction as Q
    # Both endpoints are separated but an interior overlap is unavoidable.
    a=(-2,0,-1,1);b=(2,0,3,1);c=(0,0,1,1)
    m,t=affine_separating_margin(a,b,c,c);assert m==-1 and 0<t<1
    m,t=affine_separating_margin((0,0,1,1),(0,0,1,1),(2,0,3,1),(2,0,3,1));assert m==1
