"""New acceptance tests; no CARLA/sensor or global SC claim."""
import sys,os,copy
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

def test_delayed_contact_revises_only_current_knowledge():
    from rampd_core.learning.rolling_resource_history import PublicSampledResourceRegistry
    r=PublicSampledResourceRegistry('task',['a'],['r']);key=('a','r')
    p=r.advance(0,{});r.advance(1,{});r.advance(2,{})
    r.revise_delivered(0,{key:True},delivery_tick=2);r.revise_delivered(1,{key:False},delivery_tick=2)
    assert r.snapshot()['rows'][0]['past_exit_allowed']==[True] and r.snapshot()['rows'][0]['contact_allowed']==[False,True]
    assert p['rows'][0]['past_exit_allowed']==[False]
    old=r.snapshot()
    with pytest.raises(ValueError):r.revise_delivered(0,{key:False},delivery_tick=2)
    with pytest.raises(ValueError):r.revise_delivered(1,{key:False},delivery_tick=1)
    assert r.snapshot()==old

def test_delivered_anchor_geometry_and_cv_score():
    import torch
    from rampd_core.learning.public_track_inputs import build_estimated_anchor_inputs,estimated_anchor_extra
    from rampd_core.learning.task_world_selection import sampled_resource_events
    from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
    from rampd_core.learning.joint_decoder import FactualJointModel
    from rampd_core.learning.persistent_actor_modes import PersistentActorModes
    from rampd_core.learning.joint_response_rollout import JointResponseRollout
    def actor(i,x,v):return dict(id=i,category='vehicle',state=[x,0.,0.,v,0.,4.,2.])
    ego=actor('ego',0.,2.);other=actor('other',4.,1.);frames=[dict(time_s=0.,actors=[ego,actor('other',3.9,.9)]),dict(time_s=.1,actors=[ego,other]),dict(time_s=.2,actors=[ego])]
    tracks=[dict(id='ego',actor=ego,source_time_s=.2,received_time_s=.2,snapshot_cutoff_s=.2),dict(id='other',actor=other,source_time_s=.1,received_time_s=.2,snapshot_cutoff_s=.2)]
    maps=[dict(id='lane',kind='lane',start=[0.,0.],end=[10.,0.],successors=0,predecessors=0)]
    x,m=build_estimated_anchor_inputs(frames,'ego',maps,tracks,cutoff_time_s=.2,mode='TRACKED_PUBLIC',horizon=3)
    assert m['estimated_actor_ids']==['other'] and x['history'][0,1,-1,9]==0
    extra=estimated_anchor_extra(frames,m,x);assert float(extra[0,1,0])==pytest.approx(1.)
    a=x['anchor_state'];xy=(a[:,:,None,:2]+a[:,:,None,4:6]*x['dt'][:,None,:,None])[:,None]
    polys={'r':[[3.,-2.],[6.,-2.],[6.,2.],[3.,2.]]};assert sampled_resource_events(xy,x,polys,[1])['resource:r:1']['initial_occupied']==[True]
    b=FactualJointModel(d=16,modes=3,neighbors=4);c=ResourcePredictionCycle(b,PersistentActorModes(copy.deepcopy(b)),JointResponseRollout(copy.deepcopy(b)))
    cand=torch.cat((torch.zeros(1,3,2),x['dt'][...,None]),-1);scores,work=c.score(x,{'p':cand},polys,improved=False,forecast='cv');assert 'p' in scores and work['encoder_calls']==0

def test_calibration_config_extended_and_legacy():
    from actuator_readiness import calibration_targets
    from straight_shadow_anchor import warmup_config
    assert calibration_targets(2.5,'rise')==[2.5+.25*i*.1 for i in range(1,5)]
    t=calibration_targets(2.5,'triangle',ticks=8,rate=.3);assert t[3]>t[0] and t[-1]==pytest.approx(2.5)
    p=calibration_targets(2.5,'pulse',ticks=9);assert p[2]==p[3]==p[5] and p[-1]==pytest.approx(2.5)
    assert warmup_config(settle=True,target_speed=1.8)['target_speed_mps']==1.8
    with pytest.raises(ValueError):warmup_config(target_speed=1.8)
    with pytest.raises(ValueError):calibration_targets(3.3,'rise',ticks=12,rate=.5)

def test_margin_quality_no_collision_sentinel_and_rank_order():
    from rampd_core.multistage_resource_planner import step_margin_evidence,suffix_quality
    r={'rows':[dict(start='0',end='1',road_lower=150.,collision_lower=100.,friction_upper=.1)]}
    q=step_margin_evidence(r,z_has_obstacles=False,offset=0,length=1);assert q==[.9]
    p={'w':{'path':[(1.,0.)]}};better={'w':{'path':[(.5,0.)]}}
    assert suffix_quality(better,{'w':q})>suffix_quality(p,{'w':q})
    assert suffix_quality(better,{'w':[.8]})<suffix_quality(p,{'w':q})

def test_native_anytime_pending_and_suffix():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('Native required')
    from rampd_core.multistage_resource_planner import ResourceExecution,suffix_quality
    from rampd_core.curved_branch_reference import INITIAL
    from probe_multistage_velocity_planner import task_and_bank
    from replay_curved_execution import plant
    t,b=task_and_bank();e=ResourceExecution(t,INITIAL,[sum(x)/2 for x in INITIAL]);r=e.plan(b,first=True);assert r['completion_certified'];old=e.pending
    q=e.refine_pending(b,soft_seconds=0.);assert not q['accepted'] and e.pending==old
    q=e.refine_pending(b,soft_seconds=20.);new=e.pending
    assert suffix_quality(new['policy'],new['quality'])>=suffix_quality(old['policy'],old['quality'])
    if q['accepted']:assert suffix_quality(new['policy'],new['quality'])>suffix_quality(old['policy'],old['quality'])
    x,_=plant(e.point,new['control'],(0.,0.),new['certificate']);e.observe(1,x,t['worlds']['0']['observations'][0]);old=e.prior
    q=e.plan([p[1:] for p in b],refine_inherited=True,soft_seconds=0.);assert q['completion_certified'] and not q['refinement']['accepted'] and q['policy']==old['policy']
