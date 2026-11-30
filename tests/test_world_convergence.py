import pytest,torch,math
from rampd_core.datasets.sampled_label_contract import first_sample_support,sampled_transitions
from rampd_core.datasets.joint_response_reference import rollout
from rampd_core.datasets.world_distribution import JointWorldDistribution,public_frame,first_mark
from rampd_core.datasets.public_map_context import bind_public_lane_signals
from rampd_core.learning.marked_transition import marked_prefix

def test_sampled_support_missing_hole():
    assert first_sample_support([False,None,True,False])=={'allowed':[False,False,True,True,False],'known':True}
    assert first_sample_support([None,False])['allowed']==[True,True,False]
    assert sampled_transitions([False,None,True,False])==[None,None,'EXIT']

def test_no_null_map_identity():
    s=dict(scenario_id='s',source_map_sha256=None,static_map_digest='abc',cutoff=1,actors=[dict(lane_hypotheses=[dict(lane_id='x')])]);o=dict(scenario_id='s',source_map_sha256=None,lane_id='x',channel='DIRECT_OBSERVATION',state='GREEN',evidence_time=0,available_at=1)
    with pytest.raises(ValueError):bind_public_lane_signals(s,[o])
    assert bind_public_lane_signals(s,[dict(o,static_map_digest='abc')])['actors'][0]['lane_hypotheses'][0]['public_signal'] is None

def test_persistent_world_same_prefix_and_horizon():
    c=dict(family=0,wait=0,ack=1,release=(0,2,0,1),reaction=(0,1,2,3),steps=30);a=rollout(**c);b=rollout(**c,initial_ack=5)
    f=JointWorldDistribution([a,b]);assert f.update(public_frame(a['frames'][0]));p=f.predict(8);assert len(p['world_ids'])==2 and sum(p['event'])==1 and sum(x>0 for x in p['event'])>1
    short=f.predict(4);assert short['event'][0]==p['event'][0]+sum(p['event'][13:]) and short['event'][1:]==p['event'][1:13]
    with pytest.raises(ValueError):JointWorldDistribution([a,rollout(**dict(c,wait=8))])
    assert not f.update(('impossible',None));assert f.predict(4) is None

def test_marked_zero_survival_backward():
    z=torch.tensor([[0.,1.,2.]],requires_grad=True);p=torch.cat((torch.full((1,1),-torch.inf),z.log_softmax(-1),torch.full((1,3),-torch.inf)),1);q=marked_prefix(p,1);assert q[0,0].isneginf();(-q[0,1]).backward();assert torch.isfinite(z.grad).all()

def test_native_log_rejects_no_tests():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('check_native_ctest',Path(__file__).resolve().parents[1]/'scripts/check_native_ctest.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    with pytest.raises(ValueError):m.parse('Test project /tmp\n')
    s='\n'.join(f'{i}/3 Test #{i}: {n} .... Passed 0.01 sec' for i,n in enumerate(sorted(m.EXPECTED),1))+'\n100% tests passed, 0 tests failed out of 3\n';assert m.parse(s)['tests']==3

def test_partial_marked_support_structural_zeros():
    from rampd_core.learning.marked_transition import marked_support_nll,protocol_marked_log_probs
    h=torch.zeros(1,2,requires_grad=True);m=torch.zeros(1,2,3,requires_grad=True);mask=torch.tensor([[[False,False,False],[True,False,False]]]);p=protocol_marked_log_probs(h,m,mask);allowed=torch.tensor([[True,False,False,False,True,False,False]])
    assert marked_support_nll(p,allowed,torch.tensor([True])).item()==pytest.approx(0.)
    a=allowed.clone();a[0,0]=False;loss=marked_support_nll(p,a,torch.tensor([True]));loss.backward();assert torch.isfinite(h.grad).all() and torch.isfinite(m.grad).all()
    with pytest.raises(ValueError):marked_support_nll(p,torch.tensor([[False,True,False,False,False,False,False]]),torch.tensor([True]))
    assert marked_support_nll(p,a,torch.tensor([False])) is None
