import sys,math,json
from pathlib import Path
from fractions import Fraction as Q
import torch,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.finite_receding_planner import optimize_cell,roll_public_game
from rampd_core.learning.actuated_world_context import ActuatedRegionContext
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments,empirical_response
from rampd_core.learning.persistent_actor_modes import PersistentActorModes
from test_phase7c_planner_evidence import fixture


def test_minimax_not_first_feasible_and_omitted_cost_witness():
    # Both routes feasible. Original returns first (A), but B is faster in w0
    # and worse in w1. A is globally optimal. Omitted world has no safety failure,
    # only objective counterexample; it still needs expansion.
    g=CommitmentGame((World('w0',(Route('A','a',0,10,3,0),Route('B','b',0,10,1,0))),World('w1',(Route('A','a',0,10,3,0),Route('B','b',0,10,5,0)))),Task('G',10,('A','B')))
    r=optimize_cell(g,g.root,0,proposals=(0,));assert r['status']=='OPTIMAL_FINITE_CLASS' and r['objective']=='3' and r['policy']['action']=='A' and r['trace'][0]['counterexample']==1
    z=optimize_cell(g,g.root,0,proposals=(0,),budget=1);assert z['status']=='UNKNOWN_BUDGET' and z['policy'] is None
    single=optimize_cell(g,(0,),0,proposals=(0,));assert single['policy']['action']=='B' and single['objective']=='1'


def test_rolling_zero_probability_does_not_remove_support():
    g=CommitmentGame((World('a',(Route('A','a',1,4,1,0),),1,'A'),World('b',(Route('B','b',1,4,1,0),),1,'B')),Task('G',4,('A','B')))
    r=roll_public_game(g,1,proposal_order=(0,),weights={0:Q(1),1:Q(0)});assert r['status']=='COMPLETED_DECLARED_TASK' and r['steps'][0]['support']==[0,1] and r['steps'][-1]['support']==[1] and r['steps'][-1]['posterior'] is None and r['arrival']=='2'


def test_actuated_sampled_empty_not_swept_permission():
    h=torch.tensor([[[1.,0.]]]);d=torch.ones(1,1,2);pos=torch.zeros(1,1,1,2);v=pos.clone()
    def run(proxy):
        c=ActuatedRegionContext(scene_id='s',actor_ids=('ego',),world_ids=('w',),cutoff=0.,polygon=[(5,-1),(6,-1),(6,1),(5,1)],heading=h,dimensions=d,directions={'ego':'A'},delivery_ticks={'ego':1},linear_translation_proxy=proxy)
        for j in range(8):c(dict(scene_id='s',actor_ids=('ego',),world_ids=('w',),cutoff=0.,step=j,interval_start_s=j/10),pos,v)
        return c.audit
    a=run(False);b=run(True);assert all(r['worlds'][0]['controller']['permit'] is None for r in a);assert any(r['worlds'][0]['controller']['permit']=='A' for r in b);assert b[0]['worlds'][0]['public_messages']['ego'] is None


def test_sample_atom_identity_binding():
    xy=torch.zeros(1,1,1,2,2,2);xy[:,:,:,1,:,0]=1.;p=dict(xy=xy,scene_logits=torch.zeros(1,1),local_log_weights=torch.log(torch.tensor([[[[.5,.5]]]])));q,s=sample_joint_assignments(p,draws=32);paths=torch.stack([r['xy'] for r in q['worlds']])[None];assert len(s['assignments'])==2
    with pytest.raises(ValueError):empirical_response(paths.flip(1),torch.zeros(1,1,2),s,assignments=list(reversed(s['assignments'])))
    assert empirical_response(paths,torch.zeros(1,1,2),s,assignments=s['assignments'])['mass'].sum()==pytest.approx(1.)


def test_mixed_basis_distinct_alternatives_and_mass():
    row,b,m,_=fixture();x,c=b['inputs'],b['candidate'];base=m.base;old=PersistentActorModes(base,local_modes=9,motion_basis='legacy_additive');new=PersistentActorModes(base,local_modes=9,motion_basis='delayed_replacement');mixed=PersistentActorModes(base,local_modes=9,motion_basis='mixed_progress_restart');mixed.load_state_dict(old.state_dict());new.load_state_dict(old.state_dict());o=old(x,c);n=new(x,c);q=mixed(x,c);assert torch.equal(q['xy'][:,:,:,2:5],o['xy'][:,:,:,2:5]);assert torch.equal(q['xy'][:,:,:,5:],n['xy'][:,:,:,5:]);assert torch.equal(q['xy'][:,:,:,1],n['xy'][:,:,:,1]);assert torch.allclose(q['local_log_weights'].exp().sum(-1),torch.ones_like(q['local_log_weights'][...,0]))
