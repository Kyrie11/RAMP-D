import itertools,random,math,copy
import pytest,torch
from rampd_core.public_prefix_selection import select_prefix_policy
from rampd_core.learning.resource_partial_labels import transition_support,cdf_brier_bounds
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.persistent_actor_modes import PersistentActorModes
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle

def test_prefix_exact_vs_product():
 rng=random.Random(17)
 for _ in range(500):
    W=tuple(range(rng.randrange(1,5)));P=list(itertools.product(range(3),repeat=2));k=rng.randrange(3);eps=rng.choice((0.,.1,.5));cells=[(w,p,rng.randrange(5)/10,rng.randrange(5)/10) for w in W for p in P if rng.random()<.65];by={w:[(p,m,c) for v,p,m,c in cells if v==w] for w in W};a=[]
    for zs in itertools.product(*(by[w] for w in W)):
        ps=tuple(z[0] for z in zs)
        if any(p[:k]!=ps[0][:k] for p in ps):continue
        a.append((min(z[1] for z in zs),max(z[2] for z in zs),ps))
    got,work=select_prefix_policy(W,cells,k,eps)
    assert work['cartesian_upper']==len(a)
    if not a:assert got is None;continue
    best=max(z[0] for z in a);v=min((z for z in a if z[0]>=best-eps),key=lambda z:(z[1],-z[0],z[2]));assert (got['margin'],got['cost'],got['paths'],got['best_certified_margin'])==(*v,best)

def test_partial_transition_exact_completions():
 for bits in itertools.product((None,False,True),repeat=5):
    choices=[(False,True) if b is None else (b,) for b in bits]
    for kind in ('enter','release'):
        allowed=sorted({next((j for j,(x,y) in enumerate(zip(v,v[1:]),1) if (not x and y if kind=='enter' else x and not y)),0) for v in itertools.product(*choices)})
        assert transition_support(bits,kind)==allowed
        a=cdf_brier_bounds([.1,.2,.3,.4],allowed);assert 0<=a[0]<=a[1]<=1

def test_prediction_cycle_identity_and_reuse():
 torch.manual_seed(2);base=FactualJointModel(8,3,4);pm=PersistentActorModes(copy.deepcopy(base),local_modes=5);fm=JointResponseRollout(copy.deepcopy(base));cycle=ResourcePredictionCycle(base,pm,fm,draws=3)
 x=dict(history=torch.tensor([[[[0.,0.,0.,1.,1.,0.,4.,2.,0.,1.]],[[4.,0.,0.,1.,0.,0.,4.,2.,0.,1.]]]]),category=torch.tensor([[[1.,0,0,0,0]]*2]),map=torch.zeros(1,1,16),actor_mask=torch.ones(1,2,dtype=torch.bool),map_mask=torch.ones(1,1,dtype=torch.bool),dt=torch.tensor([[.1,.2]]));c=torch.tensor([[[.1,0,.1],[.2,0,.2]]]);polys={'r':[(1,-1),(2,-1),(2,1),(1,1)]}
 z,w=cycle.score(x,{'a':c,'b':c.clone()},polys,improved=True);assert z['a']==z['b'] and w['encoder_calls']==1 and w['candidates']==2
 with pytest.raises(ValueError):cycle.score(x,{'a':c+1},polys,improved=False)
 with torch.no_grad():fm.base.mode.add_(1)
 with pytest.raises(ValueError):ResourcePredictionCycle(base,pm,fm)

def test_native_pre_receipt_cannot_delete_world():
 from rampd_core.rolling_curve_planner import select_verified
 from rampd_core.curved_branch_reference import INITIAL,WORLDS
 with pytest.raises(ValueError):select_verified(INITIAL,WORLDS,['upper'],0,1,[((0.,0.),)*4],max_checks=0)


def test_joint_capacity_not_marginal_product_and_group_union():
 from rampd_core.learning.resource_partial_labels import joint_capacity_bounds,union_contacts
 # Opposite-world occupancy has marginal p=.5 for both, but never co-occurs.
 a=[[True,False],[False,True]];b=[[False,True],[True,False]]
 q=joint_capacity_bounds({'a':a,'b':b},{'a':1,'b':1},1,[.5,.5],0.,roster_complete=True);assert q['any_excess_probability_bounds']==[0.,0.]
 q=joint_capacity_bounds({'a':a,'b':a},{'a':1,'b':1},1,[.5,.5],0.,roster_complete=True);assert q['any_excess_probability_bounds']==[1.,1.] and q['excess_probability_bounds']==[[.5,.5],[.5,.5]]
 # Same vehicle occupying two member resources counts once in a conflict group.
 z=union_contacts([a,b]);q=joint_capacity_bounds({'a':z},{'a':1},1,[.5,.5],0.,roster_complete=True);assert q['any_excess_probability_bounds']==[0.,0.]
 q=joint_capacity_bounds({'a':z},{'a':1},1,[.5,.5],0.,roster_complete=False);assert q['any_excess_probability_bounds']==[0.,1.]


def test_raw_lidar_clusters_no_teacher_input_and_unknown_clock():
 import numpy as np
 from rampd_core.public_lidar_clusters import cluster_points,lidar_cluster_frame
 a=np.array([[3.,0.,-1.,1.],[3.1,0.,-.9,1.],[3.,.1,-1.,1.],[15.,0.,-2.5,1.]],dtype='<f4');z=cluster_points(a[:,:3]);assert len(z)==1 and z[0]['point_count']==3
 x=lidar_cluster_frame(a.tobytes(),frame=1,timestamp=.1,expected_frame=1,expected_time=.1);assert x['clusters']==z and not x['support_update_allowed']
 y=lidar_cluster_frame(a.tobytes(),frame=2,timestamp=.1,expected_frame=1,expected_time=.1);assert y['clusters'] is None and not y['support_update_allowed']
