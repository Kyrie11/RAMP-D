import sys
from pathlib import Path
import torch
import pytest
from rampd_core.learning.joint_response_rollout import response_allowed,smooth_first_hit,auxiliary_nll,geometry_features,JointResponseRollout,response_outputs
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.datasets.collate import collate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_joint_response_rollout import fixtures
from probe_sumo_queue_intervention import compare
from probe_temporal_teacher_reuse import evidence
from run_task_policy_pilot import make_game


def test_allowed_mask_missing_then_known_and_no_imputation():
    b=collate(fixtures()['training'][:1]);t=b['target'].clone();v=b['valid'].clone();v[0,2]=False;t[0,2]=float('nan');v[0,2,0]=True;t[0,2,0]=b['inputs']['history'][0,2,-1,:2];v[0,2,3]=True;t[0,2,3]=t[0,2,0]+torch.tensor([1.,0.]);a,s=response_allowed(b['inputs'],t,v);assert a[0,2].nonzero().flatten().tolist()==[2,3,4];assert s[0,2] and not s[0,0]


def test_soft_distribution_is_normalized_and_gradient_reaches_xy():
    xy=torch.tensor([[[[[.1,0.],[.4,0.],[.6,0.]]]]],requires_grad=True);anchor=torch.zeros(1,1,2);w=torch.ones(1,1);p=smooth_first_hit(xy,anchor,w);assert torch.allclose(p.sum(-1),torch.ones(1,1));assert (p>=0).all();loss=auxiliary_nll(p,torch.tensor([[[False,False,True,False]]]),torch.tensor([[True]]));loss.backward();assert xy.grad.abs().sum()>0
    p=smooth_first_hit(torch.zeros_like(xy),anchor,w,epsilon=0);assert torch.equal(p,torch.tensor([[[1.,0.,0.,0.]]]))


def test_joint_feedback_initial_identity_prefix_and_no_teacher_future():
    torch.manual_seed(4);b=collate(fixtures()['training'][:2]);x=b['inputs'];c=b['candidate'];base=FactualJointModel(16,3,4);m=JointResponseRollout(base);p=m(x,c);ref=base(x,c);assert torch.allclose(p['xy'][:,:,1:],ref['xy'][:,:,1:],atol=3e-5);assert torch.allclose(p['xy'][:,:,0],c[:,None,:,:2].expand(-1,3,-1,-1));assert all(not p.requires_grad for p in base.parameters());
    with torch.no_grad():m.delta.weight.fill_(.02);c2=c.clone();c2[:,15:,:2]+=3;p=m(x,c);q=m(x,c2);assert torch.allclose(p['xy'][...,:15,:],q['xy'][...,:15,:]);assert torch.equal(p['logits'],q['logits']);mass=response_outputs(p,x)['mass'];assert torch.allclose(mass.sum(-1),torch.ones_like(mass[...,0]));
    with pytest.raises(ValueError):JointResponseRollout(FactualJointModel(16,3,4,query_modes=True))


def test_geometry_two_leaders_and_overlap():
    p=torch.tensor([[[[0.,0.],[3.,0.],[9.,0.],[4.,-5.]]]]);v=torch.tensor([[[[0.,0.],[1.,0.],[2.,0.],[0.,2.]]]]);h=torch.tensor([[[[1.,0.],[1.,0.],[1.,0.],[0.,1.]]]]);d=torch.tensor([[[4.,2.]]*4]);a=torch.ones(1,4,dtype=torch.bool);g=geometry_features(p,v,h,d,a,a);assert g[0,0,0,1]==1 and g[0,0,0,2]==pytest.approx(-1/20);assert g[0,0,0,5]==1 and g[0,0,0,7]==pytest.approx(2/15);assert g[0,0,0,8]==1


def test_temporal_replay_targets_and_sim_repeat_gate():
    r=evidence(make_game(34000));assert r['physical_margin'] is None and not r['formal_sc'];
    def trace(offset):return [dict(tick=j,state={i:[j*offset,0.] for i in ('ego','B','C')}) for j in range(3)]
    assert compare(trace(0),trace(0),trace(1))['paired_replay_pass'];assert not compare(trace(0),trace(1),trace(1))['paired_replay_pass']


def test_existing_region_context_bridge_zero_projection_and_clock():
    from rampd_core.learning.world_context import RegionContext,ClosureHypothesis
    b=collate(fixtures()['training'][:1]);x=b['inputs'];c=b['candidate'];cur=x['history'][:,:,-1];m=JointResponseRollout(FactualJointModel(16,3,4));ids=('ego','A','B','C');worlds=('a','b','c');r=RegionContext(scene_id='test',actor_ids=ids,cutoff=0.,polygon=[(-1,-2),(2,-2),(2,2),(-1,2)],worlds=[ClosureHypothesis(w,.2,1.,.3) for w in worlds],heading=cur[...,[3,2]],actor_mask=x['actor_mask'],dimensions=cur[...,6:8]);
    with torch.no_grad():
        a=m(x,c);p=m(x,c,context_step=r,context_identity=dict(scene_id='test',actor_ids=ids,world_ids=worlds,cutoff=0.));assert torch.equal(a['xy'],p['xy']);assert p['context_known'].any();assert r.audit[2]['worlds'][0]['actual_restriction'] and not r.audit[2]['worlds'][0]['perceived'];assert r.audit[5]['worlds'][0]['perceived'];assert not p['formal_sc']


def test_v3_joint_path_compatibility_is_not_reweighted():
    from rampd_core.learning.joint_v3_review import review_v3_paths
    from rampd_core.learning.response_world_proposal import Actor
    from probe_physical_response_proposal import inputs_for
    from rampd_core.learning.reversible_response import ReversibleResponse
    b=collate(fixtures()['training'][:1]);x=b['inputs'];c=b['candidate'];m=FactualJointModel(16,3,4);pred=m(x,c);cur=x['history'][0,:,-1];ids=['ego','A','B','C'];initial={i:Actor(float(cur[j,0]),float(cur[j,1]),0,float(cur[j,4]),float(cur[j,6]),float(cur[j,7])) for j,i in enumerate(ids)}
    class Ck: model=ReversibleResponse(25,48)
    result=review_v3_paths(pred,x['history'],ids,'B',inputs_for(initial,'B',['A']),Ck());assert sum(result['mixed_conditional_mass'])==pytest.approx(1);assert result['mode_weights']==pytest.approx(pred['logits'][0].softmax(-1).tolist());assert len(result['path_compatibility'])==3
    bad=inputs_for(initial,'B',['A']);bad['leader_candidates'][0]['projected_gap_m']+=2
    with pytest.raises(ValueError):review_v3_paths(pred,x['history'],ids,'B',bad,Ck())
