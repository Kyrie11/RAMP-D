import sys,copy,math
from pathlib import Path
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_joint_response_rollout import fixtures
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,materialize_top_worlds,atom_mass
from rampd_core.learning.task_world_selection import choose_refined_pool,candidate_actor_priority,partial_prediction_review,sampled_resource_roles
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments,empirical_response
from rampd_core.learning.protocol_world_rollout import rollout_declared_closure,receipt_state
from rampd_core.learning.world_context import ClosureHypothesis
from rampd_core.finite_world_planner import search_public_game
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from fractions import Fraction as Q


def fixture():
    torch.manual_seed(4);torch.set_num_threads(1);row=fixtures()['validation'][0];b=collate([row]);base=FactualJointModel(16,3,4);m=PersistentActorModes(base,local_modes=5).eval();adapter=JointResponseRollout(base).eval();return row,b,m,adapter


def test_hybrid_keeps_likelihood_and_required_without_changing_mass():
    row,b,m,adapter=fixture();x,c=b['inputs'],b['candidate'];p=m(x,c);top=materialize_top_worlds(p,budget=2);key=lambda r:(r['scene_mode'],r['local_modes']);required=key(top['worlds'][-1]);q,r,d=choose_refined_pool(p,x,c,adapter,[2,3],budget=4,required=[required],resource_polygons={'r':[(-10,-2),(-6,-2),(-6,2),(-10,2)]});ids=[key(z) for z in q['worlds']];assert required in ids and key(top['worlds'][0]) in ids;assert len(ids)==len(set(ids))==4 and d['pool_worlds']>=4 and d['resource_role_count']>0;assert math.fsum(z['probability'] for z in q['worlds'])+q['residual']==pytest.approx(1.);assert r['assignments']==ids;other=adapter.refine_worlds(x,c,q);assert torch.allclose(r['xy'],other['xy'],atol=1e-6);assert d['selected_pool_roles']<=d['available_pool_roles']


def test_focus_roster_and_sampled_resource_anchor():
    row,b,m,_=fixture();p=m(b['inputs'],b['candidate']);assert sorted(candidate_actor_priority(p,b['candidate'],[2,3]))==[2,3]
    with pytest.raises(ValueError):candidate_actor_priority(p,b['candidate'],[2,2])
    xy=torch.tensor([[[[[0.,0.],[10.,0.]]]]]);hist=torch.tensor([[[[-10.,0.,0.,1.,0.,0.,1.,1.,0.,1.]]]])
    r=sampled_resource_roles(xy,{'history':hist},{'R':[(-1,-1),(1,-1),(1,1),(-1,1)]},[0]);assert r['resource:R:0:enter']==[True] and r['resource:R:0:release']==[True] and r['resource:R:0:occupied_end']==[False]


def test_partial_mass_bounds_do_not_condition_on_selected():
    m=torch.tensor([[[.2,.1,.0]]],dtype=torch.double);a=torch.tensor([[[False,True,False]]]);r=partial_prediction_review(m,a,torch.tensor([.7],dtype=torch.double));assert r['brier_lower'].item()==pytest.approx(.04) and r['brier_upper'].item()==pytest.approx(.81);assert r['allowed_lower'].item()==pytest.approx(.1) and r['allowed_upper'].item()==pytest.approx(.8)
    a[:]=True;r=partial_prediction_review(m,a,torch.tensor([.7],dtype=torch.double));assert r['allowed_lower'].item()==pytest.approx(1.) and not r['informative'].item()


def test_empirical_sample_weights_distinct_from_atom_mass():
    xy=torch.zeros(1,1,1,2,2,2);xy[:,:,:,1,:,0]=1.;p=dict(xy=xy,scene_logits=torch.zeros(1,1),local_log_weights=torch.log(torch.tensor([[[[.8,.2]]]])));q,s=sample_joint_assignments(p,draws=256,seed=7);q2,s2=sample_joint_assignments(p,draws=256,seed=7);assert s==s2 and sum(s['counts'])==256;rr=torch.stack([x['xy'] for x in q['worlds']])[None];d=empirical_response(rr,torch.zeros(1,1,2),s,assignments=s['assignments']);assert d['mass'].sum()==pytest.approx(1.) and d['cdf_lower'][0,0,0]<=.2<=d['cdf_upper'][0,0,0];assert abs(d['cdf'][0,0,0].item()-.2)<.12;assert sum(s['empirical_weights'])==pytest.approx(1.) and q['represented_mass']+q['residual']==pytest.approx(1.)


def test_declared_protocol_joint_marks_unknown_not_silence():
    row,b,m,adapter=fixture();x,c=b['inputs'],b['candidate'];p=materialize_top_worlds(m(x,c),budget=3);h=[ClosureHypothesis('known',.3,2.,0.,receipt_at=.4),ClosureHypothesis('unknown',.3,2.,0.,actor_receipts=(('B',None),))];args=dict(scene_id=row['scenario_id'],actor_ids=row['actor_ids'],cutoff=0.,polygon=[(-2,-2),(2,-2),(2,2),(-2,2)],hypotheses=h,conditional_probabilities=[[.7,.3]]*3);r=rollout_declared_closure(adapter,x,c,p,**args);assert len(r['rows'])==6 and r['represented_mass']==pytest.approx(p['represented_mass']);assert r['marks'][3]['unknown_observation_mass']==pytest.approx(.3*p['represented_mass']);assert all(z['observation']==0 for z in r['marks'][3]['joint']);assert all(z['observation']==1 for z in r['marks'][4]['joint']);assert sum(z['mass'] for z in r['marks'][4]['joint'])+r['marks'][4]['joint_residual']==pytest.approx(1.);assert r['context_audit'][0]['interval_start_context'][3]['worlds'][0]['actual_restriction'];assert not r['context_audit'][0]['interval_start_context'][3]['worlds'][0]['receipt'];assert receipt_state(ClosureHypothesis('disabled',.3,2.,0.,delivery_enabled=False,actor_receipts=()),Q(1),'ego') is False
    with pytest.raises(ValueError):rollout_declared_closure(adapter,x,c,p,**dict(args,conditional_probabilities=[[.7,.2]]*3))


def test_initial_subset_and_fresh_game():
    a=Route('A','left',0,3,1,0);b=Route('B','right',0,3,1,0);r=['A','B'];task=Task('goal',3,r);r.append('BAD');assert task.allowed_routes==('A','B');g=CommitmentGame((World('wa',(a,),1,'A'),World('wb',(b,),1,'B')),task);z=search_public_game(g,['wa','wb'],initial_limit=2);assert z['status']=='VERIFIED_FINITE_POLICY' and z['selected']==['wa','wb'] and z['subset_syntheses']==1
    assert search_public_game(g,['wa','wb'],initial_limit=2,max_replays=1)['status']=='UNKNOWN_BUDGET'
    g.grid=g.grid[:-1]
    with pytest.raises(ValueError):search_public_game(g,['wa'])


def test_carla_campaign_import_does_not_replace_package():
    import importlib.util,rampd_core
    p=Path(__file__).resolve().parents[1]/'scripts'/'carla_campaign.py';spec=importlib.util.spec_from_file_location('review_campaign',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);assert sys.modules['rampd_core'] is rampd_core
