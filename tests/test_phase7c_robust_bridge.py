import copy,sys,math
from pathlib import Path
import pytest
import torch
from rampd_core.learning.public_track_inputs import build_track_inputs,build_estimated_anchor_inputs
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.persistent_actor_modes import PersistentActorModes
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.learning.multistage_search_value import cache_budget_selector

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))

def inputs():
    ego=dict(id='ego',category='vehicle',state=[0.,0.,0.,0.,0.,4.,2.]);a=dict(id='a',category='vehicle',state=[3.,0.,0.,1.,0.,4.,2.]);maps=[dict(id='m',kind='lane',start=[0.,0.],end=[20.,0.],successors=0,predecessors=0)]
    frames=[dict(time_s=0.,actors=[ego,a]),dict(time_s=1.5,actors=[ego])];r=PublicTrackRegistry();r.update([dict(actor=a,source_time_s=0.,received_time_s=0.,channel='TRACK_MEASUREMENT'),dict(actor=ego,source_time_s=1.5,received_time_s=1.5,channel='EGO_LOCALIZATION')],1.5)
    return frames,maps,r

def test_stale_anchor_not_observation_and_base_compatible():
    frames,maps,r=inputs();kwargs=dict(mode='TRACKED_PUBLIC',cutoff_time_s=1.5,horizon=3)
    x,m=build_estimated_anchor_inputs(frames,'ego',maps,r.snapshot(),**kwargs);assert m['actor_ids']==['ego','a'] and m['estimated_actor_ids']==['a'];assert x['anchor_state'][0,1,0]==4.5 and not x['history'][0,1,:,9].any()
    net=FactualJointModel(d=16,modes=3,neighbors=4,motion_context=True,local_history=True).eval();candidate=torch.zeros(1,3,3);assert torch.isfinite(net(x,candidate)['xy']).all()
    p=PersistentActorModes(net)
    with pytest.raises(ValueError,match='estimated anchor'):p(x,candidate)
    y,_=build_track_inputs(frames,'ego',maps,**kwargs);z,_=build_estimated_anchor_inputs(frames,'ego',maps,r.snapshot(),max_age_s=0.,**kwargs)
    assert torch.equal(net(y,candidate)['xy'],net(z,candidate)['xy'])
    bad=r.snapshot();bad[0]['received_time_s']=2.
    with pytest.raises(ValueError):build_estimated_anchor_inputs(frames,'ego',maps,bad,**kwargs)

def test_cache_selector_cost_and_no_world_drop():
    t={'horizon':1,'worlds':{'a':{'observations':['x']},'b':{'observations':['y']}}};p=((0.,0.),);q=((1.,0.),);cells=[(w,s) for s in (p,q) for w in t['worlds']];pen={c:0. for c in cells};sel=cache_budget_selector(t,tuple(t['worlds']),pen)
    assert sel(cells,(),{p:1,q:0}) in (('a',q),('b',q))
    assert sel([('b',q)],(('a',q,'PASS'),),{q:0})==('b',q)

def test_native_public_task_binding():
    from rampd_core.public_task_support import bind_public_task
    from rampd_core.curved_branch_reference import INITIAL,generate
    from rampd_core.multistage_resource_planner import verify_candidate
    from probe_multistage_velocity_planner import task_and_bank
    t,bank=task_and_bank();ego=dict(id='ego',category='vehicle',state=[0.,0.,0.,2.,0.,4.,2.]);a=dict(id='other',category='vehicle',state=[100.,0.,0.,0.,0.,4.,2.]);rows=[dict(id=i['id'],actor=i,source_time_s=0.,received_time_s=0.) for i in (ego,a)];b={'other':dict(center_speed_cap_mps=1.,measurement_radius_m=.01,dimensions_upper_m=[4.,2.,2.],basis='TEST_ONLY')}
    kw=dict(cutoff=0,roster=('ego','other'),roster_complete=True,ego_id='ego',frame='DECLARED_TASK_LOCAL_METRES')
    far=bind_public_task(t,rows,b,**kw);assert far['task'] and all(len(w['obstacles'])==1 for w in far['task']['worlds'].values())
    p=bank[3];cert=generate(INITIAL,p);assert verify_candidate(far['task'],INITIAL,p,cert,'0')['status']=='PASS'
    near=copy.deepcopy(rows);near[1]['actor']['state'][0]=8.;n=bind_public_task(t,near,b,**kw);assert verify_candidate(n['task'],INITIAL,p,cert,'0')['status']!='PASS'
    assert bind_public_task(t,rows,b,**(kw|{'roster_complete':False}))['task'] is None
    assert bind_public_task(t,rows[:1],b,**kw)['task'] is None
    assert t['worlds']['0']['obstacles']==[]
