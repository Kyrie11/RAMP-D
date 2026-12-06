import sys,time,copy
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from actuator_readiness import drive_initialization,warmup_readback
from rampd_core.learning.stale_residual_adapter import controlled_stale,StaleResidualAdapter
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
from rampd_core.continuous_resource_contract import possible_intervals
from rampd_core import budgeted_refinement as br


def test_drive_init_two_phases():
    calls=[]
    def tick(c):
        calls.append(c);return dict(c)
    r=drive_initialization(tick);assert r['status']=='DRIVE_READY'
    assert [c['manual_gear_shift'] for c in calls]==[True,False]
    assert all(c['brake']==1 and c['throttle']==0 for c in calls)


def test_drive_init_neutral_failure():
    r=drive_initialization(lambda c:dict(c,gear=0),max_ticks=3)
    assert r['status']=='DRIVE_INIT_UNRESOLVED' and len(r['records'])==3


def test_stalled_readback_is_not_proof():
    f=[dict(time_s=.1,actors=[dict(id='target',state=[0.,0.,0.,0.,0.,4.,2.])])]
    s=[dict(time_s=.1,frame=1,control_readback=dict(gear=0,throttle=.25,brake=0.))]
    r=warmup_readback(f,s);assert r['status']=='NEUTRAL_NO_MOTION_WITH_THROTTLE' and not r['physical_authorization']


def scene():
    h=torch.zeros(1,3,26,10);h[...,3]=1;h[...,4]=1;h[...,6:8]=2;h[...,8]=torch.arange(-25,1)*.1;h[...,9]=1;h[...,0]=h[...,8]+torch.arange(3)[None,:,None]*4
    h[:,2,10,9]=0
    x=dict(history=h,category=torch.zeros(1,3,5),map=torch.zeros(1,2,16),actor_mask=torch.ones(1,3,dtype=torch.bool),map_mask=torch.ones(1,2,dtype=torch.bool),dt=torch.tensor([[.1,.2,.3]]))
    c=torch.zeros(1,3,3);c[...,2]=x['dt'];return x,c


def test_adapter_normal_identity_and_stale_gradient():
    x,c=scene();base=FactualJointModel(d=16,modes=3,neighbors=4);m=StaleResidualAdapter(base)
    a,e=controlled_stale(x,0);assert torch.equal(m(a,c,e)['xy'],base(a,c)['xy'])
    a,e=controlled_stale(x,15);assert a['anchor_is_estimate'].tolist()==[[False,True,False]] and not a['history'][0,1,:,9].any()
    before=m(a,c,e);target=before['xy'][:,0].detach()+1;mask=a['anchor_is_estimate'][...,None].expand(-1,-1,3)
    opt=torch.optim.AdamW(m.correction.parameters());loss=joint_nll(before,target,mask,family='radial_laplace');loss.backward();opt.step();after=m(a,c,e)
    assert all(p.grad is None for p in base.parameters());assert torch.equal(before['logits'],after['logits']);assert torch.equal(before['xy'][:,:,[0,2]],after['xy'][:,:,[0,2]]);assert not torch.equal(before['xy'][:,:,1],after['xy'][:,:,1])


def test_stale_suffix_values_do_not_leak():
    x,c=scene();a,e=controlled_stale(x,15);y=copy.deepcopy(x);y['history'][:,1,11:,:8]+=500;b,f=controlled_stale(y,15)
    assert torch.equal(a['history'],b['history']) and torch.equal(a['anchor_state'],b['anchor_state']) and torch.equal(e,f)


def test_score_expiry_does_not_encode():
    cycle=ResourcePredictionCycle.__new__(ResourcePredictionCycle)
    rows,meta=cycle.score({}, {'p':None},{},improved=True,deadline=time.perf_counter()-1)
    assert not rows and meta['encoder_calls']==0 and meta['budget_exhausted']


@pytest.mark.parametrize('bad',[(2,3,'r'),(1,2,'q'),(.5,2,'r')])
def test_resource_union_rejects_missing_or_overlapping_slabs(bad):
    def r(a,b,k):return dict(start=str(a),end=str(b),resources=[dict(id=k,possible_occupied=True)])
    with pytest.raises(ValueError):possible_intervals([r(0,1,'r'),r(*bad)])


def test_budget_stage_work_caps(monkeypatch):
    calls=[]
    def fake(*args,**kw):
        calls.append((kw['max_checks'],kw['max_integrations']));return dict(status='UNKNOWN',checks=1,integrations=1,elapsed_s=0.,soft_budget_overrun=False,completion_certified=False)
    monkeypatch.setattr(br,'search',fake)
    r=br.refine_under_budget({},[],['w'],0,[],seconds=10,max_checks=2,max_integrations=2,proposer=lambda *args:pytest.fail('proposal should not run'))
    assert calls==[(2,2),(1,1)] and r['checks']==2 and r['integrations']==2 and not r['completion_certified']


def test_zero_budget_no_work(monkeypatch):
    monkeypatch.setattr(br,'search',lambda *a,**k:pytest.fail('no work'))
    r=br.refine_under_budget({},[],['w'],0,[],seconds=0);assert r['status']=='UNKNOWN' and r['checks']==0


def test_snapshot_cutoff_rejection():
    from rampd_core.public_task_support import bind_public_task
    from probe_multistage_velocity_planner import task_and_bank
    t,_=task_and_bank();r=[dict(snapshot_cutoff_s=1,id='ego',actor=dict(id='ego',category='vehicle',state=[0.,0.,0.,0.,0.,4.,2.]),source_time_s=0,received_time_s=0)]
    with pytest.raises(ValueError,match='snapshot cutoff'):bind_public_task(t,r,{},cutoff=0,roster=('ego',),roster_complete=True,ego_id='ego',frame='DECLARED_TASK_LOCAL_METRES')


def test_exact_prefix_union_teacher_nonanticipative():
    from rampd_core.learning.multistage_search_value import minimum_prefix_bundle
    task=dict(horizon=2,worlds={'a':{'observations':['A','x']},'b':{'observations':['B','x']}})
    p=((0.,0.),(1.,0.));q=((0.,0.),(2.,0.));r=((1.,0.),(1.,0.));v={('a',p):'PASS',('b',q):'PASS',('b',r):'PASS'}
    out=minimum_prefix_bundle(task,('a','b'),v);assert out['paths']=={'a':p,'b':q} and out['additional_checks']==2 and out['missing_unique_prefixes']==3 and out['cost']==5
    assert minimum_prefix_bundle(task,('a','b'),v,observed=[('a',p)],cached_prefixes=[p[:1],p])['cost']==2
    assert minimum_prefix_bundle(task,('a','b'),v,max_combinations=1)['status']=='UNKNOWN_COMBINATION_BUDGET'
