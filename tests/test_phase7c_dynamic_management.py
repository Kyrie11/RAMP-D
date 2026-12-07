import os,sys,copy
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.declared_actor_motion import actor_outer,validate_actor_motion
from rampd_core.public_rule_memory import active_rule_view
from rampd_core.learning.rolling_resource_history import sampled_reentry_bounds


def test_piecewise_outer_and_gaps():
    ob=dict(obstacle=[[0.,1.],[0.,1.]],motion_segments=[dict(start='0',end='1',velocity=[[1.,2.],[0.,0.]]),dict(start='1',end='2',velocity=[[-1.,-1.],[0.,0.]])]);validate_actor_motion(ob,2)
    assert actor_outer(ob,0,2)[0][0]<=0 and actor_outer(ob,0,2)[0][1]>=3
    assert actor_outer(ob,2,2)[0][0]<=0 and actor_outer(ob,2,2)[0][1]>=2
    bad=copy.deepcopy(ob);bad['motion_segments'][1]['start']='3/2'
    with pytest.raises(ValueError):validate_actor_motion(bad,2)
    bad=copy.deepcopy(ob);bad['motion_segments'].pop()
    with pytest.raises(ValueError):validate_actor_motion(bad,2)


def test_expired_and_future_rule_not_current():
    def m(v,issue,receipt,start,end,val):return dict(resource='r',revision=v,issue=issue,receipt=receipt,effective=start,expiry=end,value=val)
    old=m(0,0,4,0,2,'OPEN');new=m(1,1,2,2,3,'CLOSED');future=m(2,3,3,5,7,'OPEN')
    assert active_rule_view([old,new,future],2)['active']['r']['value']=='CLOSED'
    assert active_rule_view([old,new,future],4)['active']=={}
    assert active_rule_view([old,new,future],5)['active']['r']['revision']==2
    assert active_rule_view([old,new,future],1)['history']==[]


def test_reentry_history_mask():
    assert sampled_reentry_bounds([(False,True)],[True])['first_reentry_allowed']==[1]
    assert sampled_reentry_bounds([(False,False)],[True])['first_reentry_allowed']==[0]
    assert sampled_reentry_bounds([(False,False),(False,True)],[True])['first_reentry_allowed']==[0,1]


def test_native_committed_policy_and_context_revocation():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    from rampd_core.multistage_resource_planner import ResourceExecution
    from replay_curved_execution import plant
    t,b=task_and_bank();t['worlds']={'0':t['worlds']['0']};t['goal'][0]=[5.,14.];t['worlds']['0']['resource_windows']=[dict(id='r1',x=[5.2,5.5],open='0',close='6'),dict(id='r2',x=[7.,7.4],open='0',close='6')]
    e=ResourceExecution(t,INITIAL,[sum(x)/2 for x in INITIAL],require_commit=True);r=e.plan([b[0]]);assert r['completion_certified'];token=e.commit_pending(expected_context=e.identity,expected_offset=0)
    with pytest.raises(ValueError):e.refine_pending([b[1]],soft_seconds=1.)
    x,_=plant(e.point,token['control'],(0.,0.),r['certificate']);e.observe(1,x,'SILENCE',commit=token);assert e.has_inherited
    assert e.revoke_context('uncovered actor')['control'] is None and not e.has_inherited
    with pytest.raises(ValueError):e.plan([],prefer_inherited=True)


def test_native_dynamic_start_certificate():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_dynamic_task_value import families
    from rampd_core.multistage_resource_planner import search
    from rampd_core.curved_branch_reference import INITIAL
    _,t,b=next(families());r=search(t,INITIAL,tuple(t['worlds']),0,b,first=False);assert r['completion_certified']


def test_history_score_is_conditioned_not_hard_support():
    import torch
    from rampd_core.learning.public_track_inputs import build_track_inputs
    from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
    from rampd_core.learning.joint_decoder import FactualJointModel
    from rampd_core.learning.persistent_actor_modes import PersistentActorModes
    from rampd_core.learning.joint_response_rollout import JointResponseRollout
    a=dict(id='ego',category='vehicle',state=[0.,0.,0.,0.,0.,2.,1.]);b=dict(id='other',category='vehicle',state=[3.,0.,0.,0.,0.,2.,1.]);maps=[dict(id='lane',kind='lane',start=[0.,0.],end=[10.,0.],successors=0,predecessors=0)]
    x,m=build_track_inputs([dict(time_s=0.,actors=[a,b])],'ego',maps,horizon=3,mode='TRACKED_PUBLIC',cutoff_time_s=0.)
    net=FactualJointModel(d=16,modes=3,neighbors=4);c=ResourcePredictionCycle(net,PersistentActorModes(copy.deepcopy(net)),JointResponseRollout(copy.deepcopy(net)));cand=torch.cat((torch.ones(1,3,2)*2.,x['dt'][...,None]),-1);polys={'r':[[1.,-3.],[5.,-3.],[5.,3.],[1.,3.]]}
    off,_=c.score(x,{'p':cand},polys,improved=False,forecast='cv')
    mem=dict(context_id='t',tick=2,rows=[dict(key=['t','other','r'],cutoff='2',joint_states=[[False,True]])]);on,_=c.score(x,{'p':cand},polys,improved=False,forecast='cv',resource_history=mem,actor_ids=m['actor_ids']);assert on['p']['reentry_overlap_upper']==1. and on['p']['score']<off['p']['score']
    assert on['p']['cooccupancy_fraction']==off['p']['cooccupancy_fraction']


def test_native_new_observation_revokes_old_policy():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    from rampd_core.multistage_resource_planner import ResourceExecution
    from replay_curved_execution import plant
    t,b=task_and_bank();e=ResourceExecution(t,INITIAL,[sum(x)/2 for x in INITIAL],require_commit=True);r=e.plan(b);assert r['completion_certified'];token=e.commit_pending(expected_context=e.identity,expected_offset=0);x,_=plant(e.point,token['control'],(0.,0.),r['certificate'])
    for point,obs,commit in [(x,'NEW_RULE_UNCOVERED',token),([999.,*x[1:]],'SILENCE',token),(x,'SILENCE',dict(token,control=[99.,0.]))]:
        q=copy.deepcopy(e)
        with pytest.raises(ValueError):q.observe(1,point,obs,commit=commit)
        assert q.failed and not q.has_inherited and q.pending is None


def test_native_managed_cycle_commit_and_refine():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL,digest
    from rampd_core.multistage_resource_planner import ResourceExecution
    from replay_curved_execution import plant
    t,b=task_and_bank();t['worlds']={'0':t['worlds']['0']};t['goal'][0]=[5.,14.];t['worlds']['0']['resource_windows']=[dict(id='r1',x=[5.2,5.5],open='0',close='6'),dict(id='r2',x=[7.,7.4],open='0',close='6')]
    e=ResourceExecution(t,INITIAL,[sum(x)/2 for x in INITIAL],require_commit=True);r=e.managed_cycle([b[0],b[1]],soft_seconds=20.,refinement_seconds=5.)
    assert r['completion_certified'] and r['refinement']['accepted'];assert r['control']==[-.5,0.] and r['commit']['certificate_digest']==digest(r['certificate'])
    x,_=plant(e.point,r['control'],(0.,0.),r['certificate']);e.observe(1,x,'SILENCE',commit=r['commit']);assert e.has_inherited
    r=e.managed_cycle([],soft_seconds=0.);assert r['control'] is None and r['commit'] is None and not r['completion_certified']
