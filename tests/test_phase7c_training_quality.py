import itertools
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.marked_coupling import MarkCoupling,bind_mark_masses
from rampd_core.learning.rolling_resource_history import sampled_reentry_overlap_bits
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
from audit_first_training_quality import prefix_rows

def test_mark_coupling_marginal_and_mass():
    torch.manual_seed(7)
    m=MarkCoupling(4,3);x=torch.randn(5,4);e=torch.randn(5,3).log_softmax(-1);o=torch.randn(5,3).log_softmax(-1)
    z=m(x,e,o)
    assert torch.allclose(z,e[:,:,None]+o[:,None,:],atol=1e-6)
    with torch.no_grad():m.delta[-1].weight.normal_()
    z=m(x,e,o);assert torch.allclose(z.logsumexp(-1),e,atol=1e-6)
    r=bind_mark_masses([[.2,.3],[.1,.4]],[('a',0,0,.25),('b',0,0,.75),('c',1,1,1.)])
    assert r['mass_by_world']==pytest.approx({'a':.05,'b':.15,'c':.4});assert r['residual']==pytest.approx(.4)
    assert not r['support_update_allowed']
    with pytest.raises(ValueError):bind_mark_masses([[.2,.3],[.1,.4]],[('a',0,0,.25)])

def test_sampled_history_overlap_clock():
    f=[False,True,True,False,True]
    assert sampled_reentry_overlap_bits([(False,True)],f,[True]*5)==f
    assert sampled_reentry_overlap_bits([(False,False)],f,[True]*5)==[False]*4+[True]
    assert sampled_reentry_overlap_bits([(False,True)],f,[False,False,True,True,False])==[False,False,True,False,False]
    with pytest.raises(ValueError):sampled_reentry_overlap_bits([(False,True)],f,[True])

def test_prefix_target_complete_class_only():
    r=[dict(scope='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES',formal_sc=False,general_deferral=None,viability=v,family='a',receipt=1,deadline=4,split='training',choices=c,inputs=[0,1,2,*c,5],binding=str(c)) for c,v in zip(itertools.product(('upper','lower'),repeat=2),[0,-1,0,1])]
    assert prefix_rows(r)[0]['viability']==1
    r[-1]['viability']=0;assert prefix_rows(r)[0]['viability']==-1
    r[1]['viability']=0;assert prefix_rows(r)[0]['viability']==0
    with pytest.raises(ValueError):prefix_rows(r[:-1])

def test_base_only_prediction():
    torch.manual_seed(7);b=FactualJointModel(8,3,4);c=ResourcePredictionCycle(b)
    x=dict(history=torch.tensor([[[[0.,0.,0.,1.,1.,0.,4.,2.,0.,1.]],[[4.,0.,0.,1.,0.,0.,4.,2.,0.,1.]]]]),category=torch.tensor([[[1.,0,0,0,0]]*2]),map=torch.zeros(1,1,16),actor_mask=torch.ones(1,2,dtype=torch.bool),map_mask=torch.ones(1,1,dtype=torch.bool),dt=torch.tensor([[.1,.2]]));u=torch.tensor([[[.1,0,.1],[.2,0,.2]]]);polys={'r':[(1,-1),(2,-1),(2,1),(1,1)]}
    z,w=c.score(x,{'a':u},polys,improved=False);assert w['encoder_calls']==1 and 'a' in z
    with pytest.raises(ValueError):c.score(x,{'a':u},polys,improved=True)

def test_slab_cache_clock_geometry_and_capacity():
    from rampd_core.multistage_resource_planner import _SlabMemo
    from rampd_core.curved_branch_reference import GEOM,INITIAL
    c={'segments':[{'start_time_exact':[0,1],'end_time_exact':[1,1],'tube':INITIAL}]};r=[[-100,100],[-100,100]];u=(0.,0.)
    m=_SlabMemo(max_segments=2);a=m.get(c,0,u,GEOM,r);assert a==m.get(c,0,u,GEOM,r) and m.hits==1
    b=m.get(c,1,u,GEOM,r);assert b[0][0]==a[0][0]+1
    d=m.get(c,0,u,GEOM,[[-1,1],[-1,1]]);assert d[0][3]<a[0][3] and m.segments==2
