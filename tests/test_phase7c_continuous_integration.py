import copy
from pathlib import Path
import sys
import torch,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.task_world_selection import sampled_resource_events,resource_event_mass,choose_refined_pool
from rampd_core.learning.scoped_training import finite_features
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments,empirical_response
from test_phase7c_planner_evidence import fixture


def test_sampled_resource_heading_and_initial_occupancy():
    hist=torch.zeros(1,1,1,8);hist[...,3]=1;hist[...,6]=4;hist[...,7]=1
    # Turn from east to north; a small polygon ahead of the new heading is
    # missed by the frozen heading proxy, not an independent safety claim.
    xy=torch.tensor([[[[[0.,2.],[0.,4.]]]]]);x={'history':hist,'dt':torch.tensor([[1.,2.]])};poly={'R':[(-.2,3.6),(.2,3.6),(.2,3.8),(-.2,3.8)]}
    a=sampled_resource_events(xy,x,poly,[0]);b=sampled_resource_events(xy,x,poly,[0],heading_policy='velocity_proxy');key='resource:R:0'
    assert a[key]['first_enter_bin']==[2] and b[key]['first_enter_bin']==[1]
    r=resource_event_mass(b,[.3],.7);assert r[key]['entered_by'][0]==pytest.approx([.3,1.])
    assert r[key]['initial_occupied']==pytest.approx([0.,.7])
    with pytest.raises(ValueError):resource_event_mass(b,[.3],.8)
    with pytest.raises(ValueError):sampled_resource_events(xy,x,poly,[0],heading_policy='actual_yaw')


def test_mandatory_task_focus_and_mass():
    row,b,m,adapter=fixture();x,c=b['inputs'],b['candidate'];p=m(x,c)
    q,r,d=choose_refined_pool(p,x,c,adapter,[1,2],budget=4,max_query_actors=1,required_actors=[2]);assert d['focus_actors']==[2] and d['required_task_actors']==[2]
    assert q['represented_mass']+q['residual']==pytest.approx(1.)
    with pytest.raises(ValueError):choose_refined_pool(p,x,c,adapter,[1,2],budget=4,max_query_actors=1,required_actors=[1,2])


def test_mc_identity_required():
    xy=torch.zeros(1,1,1,2,2,2);pred=dict(xy=xy,scene_logits=torch.zeros(1,1),local_log_weights=torch.log(torch.tensor([[[[.5,.5]]]])));q,s=sample_joint_assignments(pred,draws=8);paths=torch.stack([r['xy'] for r in q['worlds']])[None]
    with pytest.raises(ValueError):empirical_response(paths,torch.zeros(1,1,2),s)
    assert empirical_response(paths,torch.zeros(1,1,2),s,assignments=s['assignments'])['mass'].sum()==pytest.approx(1.)


def test_finite_features_exclude_unobserved_actual_identity_and_targets():
    w={'routes':[{'name':'A','open':'1','close':'5','traversal':'1','tail':'1'}]};x={'time':'0','support':[0,1],'observation':['SILENCE'],'source':{'task':{'deadline':'6','allowed_routes':['A']},'worlds':[w,copy.deepcopy(w)]},'targets':{'task_viability':1},'simulated_world':0};f=finite_features(x);x['targets']['task_viability']=0;x['simulated_world']=1;assert f==finite_features(x)
    x['support']=[0,0]
    with pytest.raises(ValueError):finite_features(x)


def test_native_rolling_inheritance_and_rejection():
    from rampd_core.rolling_curve_planner import RollingCurve,select_verified,public_support
    from rampd_core.curved_branch_reference import INITIAL,WORLDS,PREFIX,TAILS
    from replay_curved_execution import plant
    paths=[tuple([PREFIX]+v) for v in TAILS.values()];x=[0.,0.,0.,2.,0.,0.]
    assert select_verified(INITIAL,WORLDS,tuple(WORLDS),0,1,paths,max_checks=0)['policy'] is None
    ex=RollingCurve(WORLDS,1,x);r=ex.plan(paths);assert r['status']=='CERTIFIED_RESTRICTED_SUFFIX';x,_=plant(x,r['control'],(0,0),r['certificate']);ex.observe(1,x,'upper')
    r=ex.plan([],max_checks=0);assert r['status']=='INHERITED_RESTRICTED_SUFFIX' and r['remaining_rank']==3
    x,_=plant(x,r['control'],(0,0),r['certificate']);ex.observe(2,x,'upper');ex.worlds['upper']['opens']='99'
    with pytest.raises(ValueError):ex.plan([],max_checks=0)
    with pytest.raises(ValueError):public_support(WORLDS,1,1,'SILENCE',tuple(WORLDS))


def test_public_sensor_missing_is_not_negative():
    from rampd_core.public_frame_contract import lidar_public_frame,update_declared_observation_support
    import numpy as np
    b=np.array([[1.,2.,3.,.5]],dtype='<f4').tobytes();r=lidar_public_frame(expected_frame=7,expected_time=.35,frame=7,timestamp=.35,raw=b);assert r['point_count']==1 and r['detected_actors'] is None and r['visible_free_space'] is None
    r=lidar_public_frame(expected_frame=7,expected_time=.35,frame=None,timestamp=None,raw=None);assert r['status']=='MISSING_SENSOR_FRAME' and r['point_count'] is None
    assert lidar_public_frame(expected_frame=7,expected_time=.35,frame=8,timestamp=.4,raw=b)['status']=='UNALIGNED_SENSOR_FRAME'
    rel={'a':{'silence','msg'},'b':{'silence'}};assert update_declared_observation_support(['a','b'],rel,'msg',channel_observed=False)['support']==('a','b');assert update_declared_observation_support(['a','b'],rel,'msg',channel_observed=True)['support']==('a',)
