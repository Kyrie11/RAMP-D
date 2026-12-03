import sys, math, itertools
from pathlib import Path
import pytest
import torch
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,materialize_top_worlds,atom_mass
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.world_witness_expansion import expand_queries,response_queries,refined_response
from rampd_core.datasets.collate import collate
from rampd_core.finite_world_planner import search_public_game
from rampd_core.task_commitment_game import CommitmentGame,World,Route,Task
from rampd_core.carla_map_identity import require_map,resolve_map
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_joint_response_rollout import fixtures
from audit_sumo_resource_effects import occupancy_runs


def test_replacement_preserves_base_and_delay():
    b=collate(fixtures()['training'][:1]);x=b['inputs'];m=PersistentActorModes(FactualJointModel(16,2,4),local_modes=9,motion_basis='delayed_replacement');p=m(x,b['candidate']);base=m.base(x,b['candidate']);assert torch.allclose(p['xy'][:,:,1:,0],base['xy'][:,:,1:]);
    # Stopped B: late mode index 8 cannot drift along a moving base proposal.
    anchor=x['history'][0,2,-1,:2];assert torch.allclose(p['xy'][0,:,2,8,:18],anchor.expand_as(p['xy'][0,:,2,8,:18]));assert (p['xy'][0,:,2,8,-1]-anchor).norm(dim=-1).min()>0
    # Observed nonzero small speed must not teleport to hold.
    x['history'][0,2,-1,4]=.2;p=m(x,b['candidate']);disp=p['xy'][0,0,2,1,:,0]-anchor[0];assert disp[0]>0 and float(disp[-1].detach())==pytest.approx(.02,abs=2e-5)
    c=b['candidate'].clone();c[:,15:,:2]+=2;q=m(x,c);assert torch.allclose(p['xy'][...,:15,:],q['xy'][...,:15,:]);assert torch.equal(p['local_log_weights'],q['local_log_weights'])


def test_witness_expansion_and_residual():
    # Two actors, one scene mode. Wait dominates; one rare moving path each.
    xy=torch.zeros(1,1,2,2,4,2);xy[:,:,:,1,2:,0]=1.;lp=torch.log(torch.tensor([[[[.99,.01],[.98,.02]]]]));p=dict(xy=xy,scene_logits=torch.zeros(1,1),local_log_weights=lp);anchor=torch.zeros(1,2,2);q={'first':(0,torch.tensor([[False,True]])),'second':(1,torch.tensor([[False,True]]))}
    top=materialize_top_worlds(p,budget=1);assert top['worlds'][0]['local_modes']==(0,0)
    sel=expand_queries(p,q,budget=2);assert all(v['status']=='COVERED' for v in sel['queries'].values());assert sel['represented_mass']+sel['residual']==pytest.approx(1);assert sel['queries']['first']['full_factored_event_mass']==pytest.approx(.01);assert sel['queries']['second']['full_factored_event_mass']==pytest.approx(.02);assert sel['represented_mass']<.04
    limited=expand_queries(p,q,budget=1);assert limited['queries']['second']['status']=='BUDGET_OR_ORDER_MISS'
    missing=expand_queries(p,{'no':(0,torch.zeros(1,2,dtype=torch.bool))},budget=1);assert missing['queries']['no']['status']=='NO_POSITIVE_PROPOSAL_WITNESS'
    with pytest.raises(ValueError):expand_queries(p,q,budget=1,required=[(0,(0,0)),(0,(1,1))])
    full=materialize_top_worlds(p,budget=4);assert full['represented_mass']==pytest.approx(1.,abs=1e-12)
    out=refined_response(dict(xy=torch.stack([r['xy'] for r in sel['worlds']])[None],probabilities=[r['probability'] for r in sel['worlds']],residual=sel['residual']),anchor);m=atom_mass(p,anchor);assert torch.all(out['mass']<=m+1e-6);assert torch.all(m<=out['mass']+sel['residual']+1e-6)


def test_refinement_rejects_invalid_residual():
    b=collate(fixtures()['training'][:1]);m=PersistentActorModes(FactualJointModel(16,2,4),local_modes=5);p=m(b['inputs'],b['candidate']);proposal=materialize_top_worlds(p,budget=3);adapter=JointResponseRollout(m.base)
    proposal['residual']=float('nan')
    with pytest.raises(ValueError):adapter.refine_worlds(b['inputs'],b['candidate'],proposal)


def test_finite_public_policy_omission_and_joint_blocker():
    # Hidden world requires A or B; without a message, no common route exists.
    a=Route('A','left',0,3,1,0);b=Route('B','right',0,3,1,0);task=Task('goal',3,('A','B'))
    game=CommitmentGame((World('wa',(a,)),World('wb',(b,))),task);requests=[];r=search_public_game(game,['wa'],expand=requests.append);assert r['status']=='INFEASIBLE_FINITE' and requests==['wb'];assert r['full_support']==['wa','wb']
    assert search_public_game(game,['wa'],max_replays=1)['status']=='UNKNOWN_BUDGET'
    # Receipt at tick 1 makes the branches distinguishable and feasible.
    game=CommitmentGame((World('wa',(a,),1,'A'),World('wb',(b,),1,'B')),task);r=search_public_game(game,['wa']);assert r['status']=='VERIFIED_FINITE_POLICY' and set(r['replay'])=={'wa','wb'} and all(x['accepted'] for x in r['replay'].values())
    assert search_public_game(game,[])['status']=='VERIFIED_FINITE_POLICY'
    with pytest.raises(ValueError):search_public_game(game,['unknown'])
    def mutate(name):game.worlds=game.worlds[:1]
    with pytest.raises(ValueError):search_public_game(game,['wa'],expand=mutate)


def test_map_identity_and_sampled_occupancy_runs():
    require_map('Carla/Maps/Town06_Opt','Town06_Opt');assert resolve_map('Carla/Maps/Town06_Opt',['Town06','Town06_Opt'])=='Town06_Opt'
    with pytest.raises(RuntimeError):require_map('Town10HD_Opt','Town06_Opt')
    with pytest.raises(RuntimeError):require_map('Town06','Town06_Opt')
    with pytest.raises(ValueError):resolve_map('Town06_Opt',['Town06'])
    r=occupancy_runs([True,True,False,True]);assert r==[dict(first_occupied=0,last_occupied=1,first_known_free_after=2,anchor_overlap=True,right_censored=False),dict(first_occupied=3,last_occupied=3,first_known_free_after=None,anchor_overlap=False,right_censored=True)]


def test_declared_assignment_to_planner_bridge():
    from rampd_core.learning.world_witness_expansion import DeclaredAssignmentBridge
    b=collate(fixtures()['training'][:1]);m=PersistentActorModes(FactualJointModel(16,2,4),local_modes=5);p=m(b['inputs'],b['candidate']);adapter=JointResponseRollout(m.base)
    top=materialize_top_worlds(p,budget=1)['worlds'][0];z=(top['scene_mode'],top['local_modes']);other=(z[0],z[1][:2]+((z[1][2]+1)%5,)+z[1][3:]);bridge=DeclaredAssignmentBridge(p,{'wa':z,'wb':other},budget=1,refine=lambda q:adapter.refine_worlds(b['inputs'],b['candidate'],q));assert bridge.initial_order()==['wa']
    a=Route('A','left',0,3,1,0);r=Route('B','right',0,3,1,0);game=CommitmentGame((World('wa',(a,),1,'A'),World('wb',(r,),1,'B')),Task('goal',3,('A','B')))
    result=search_public_game(game,bridge.initial_order(),expand=bridge.request);assert result['status']=='VERIFIED_FINITE_POLICY' and len(result['replay'])==2;assert bridge.requests[0]['world']=='wb' and bridge.requests[0]['refined'];assert bridge.current['residual']>0
    bridge.request('unmapped');assert bridge.requests[-1]['status']=='UNMAPPED_VERIFIER_HYPOTHESIS'
