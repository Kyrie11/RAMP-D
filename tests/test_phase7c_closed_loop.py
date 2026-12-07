from fractions import Fraction
import sys,copy,time
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.rolling_resource_history import ResourceHistory
from rampd_core.continuous_resource_contract import possible_intervals
from rampd_core import budgeted_refinement as br
from actuator_readiness import calibration_targets


def test_history_conditioned_reentry():
    k=('mission','actor','resource');m=ResourceHistory.start(k,0,True).append(k,'.1',False)
    public=m.public_state();assert m.future_reentry_support([False,True])['first_reentry_allowed']==[2]
    assert m.future_reentry_support([False,False])['first_reentry_allowed']==[0]
    assert m.public_state()==public
    assert ResourceHistory.start(k,'.1',False).future_reentry_support([False,True])['reentry_allowed']==[False]


def test_history_gap_and_identity():
    k=('mission','actor','resource');m=ResourceHistory.start(k,0,True)
    with pytest.raises(ValueError):m.append(k,'.2',False)
    with pytest.raises(ValueError):m.append(('other','actor','resource'),'.1',False)
    m=m.append(k,'.1',None)
    assert m.future_reentry_support([True])['reentry_allowed']==[False,True]


@pytest.mark.parametrize('rows', [[],[(1,2,['r','q'])],[(0,1,['r','q'])],[(0,2,['r'])],[(0,2,[])]])
def test_resource_full_expected_coverage(rows):
    r=[dict(start=str(a),end=str(b),resources=[dict(id=k,possible_occupied=False) for k in ks]) for a,b,ks in rows]
    with pytest.raises(ValueError):possible_intervals(r,expected_start=0,expected_end=2,expected_resources=['r','q'])


def test_resource_complete_coverage():
    r=[dict(start='0',end='2',resources=[dict(id='r',possible_occupied=False),dict(id='q',possible_occupied=True)])]
    assert possible_intervals(r,expected_start=0,expected_end=2,expected_resources=['r','q'])=={'r':[],'q':[['0','2']]}


def test_proposal_admission(monkeypatch):
    monkeypatch.setattr(br,'search',lambda *a,**k:dict(status='UNKNOWN',checks=0,integrations=0,elapsed_s=0.,soft_budget_overrun=False,completion_certified=False))
    r=br.refine_under_budget({},[],['w'],0,[],seconds=.1,proposal_min_seconds=2.,verification_reserve_seconds=2.,proposer=lambda *a:pytest.fail('unadmitted expensive proposal'))
    assert r['stages'][-1]['result']=='SKIPPED_ADMISSION' and not r['completion_certified']


def test_calibration_targets():
    assert calibration_targets(2.5,'hold')==[2.5]*4
    assert calibration_targets(2.5,'rise')[-1]==pytest.approx(2.6)
    assert calibration_targets(2.5,'fall')[-1]==pytest.approx(2.4)
    with pytest.raises(ValueError):calibration_targets(4.,'hold')


def test_adapter_base_stays_eval():
    from rampd_core.learning.stale_residual_adapter import StaleResidualAdapter
    from rampd_core.learning.joint_decoder import FactualJointModel
    m=StaleResidualAdapter(FactualJointModel(d=16,modes=3,neighbors=4));m.train();assert not m.base.training and m.correction.training


def test_inherit_without_new_search(monkeypatch):
    from rampd_core import multistage_resource_planner as m
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL,digest
    task,_=task_and_bank();eng=m.ResourceExecution(task,INITIAL,[sum(v)/2 for v in INITIAL]);eng.offset=1;eng.history=[task['worlds']['0']['observations'][0]];eng.support=tuple(w for w,z in task['worlds'].items() if z['observations'][:1]==eng.history)
    p={w:dict(path=[(0.,0.)]*(task['horizon']-1),certificates=[dict(initial=INITIAL)]*(task['horizon']-1)) for w in eng.support}
    # Mock a previously bound receipt to isolate scheduling only; not proof.
    quality={w:[1.]*(task['horizon']-1) for w in eng.support}
    eng._prior=dict(offset=1,context=eng.identity,initial=eng.initial,policy=p,digest=digest(p),quality=quality,quality_digest=digest(quality));monkeypatch.setattr(m,'search',lambda *a,**k:pytest.fail('unnecessary search'))
    r=eng.plan([],prefer_inherited=True);assert r['completion_certified'] and r['checks']==0 and not r['new_certificate']


def test_physics_diagnostics_only_retrospective():
    import torch
    from test_phase7c_execution_readiness import scene
    from rampd_core.learning.stale_residual_adapter import controlled_stale,StaleResidualAdapter,physical_missingness_diagnostics
    from rampd_core.learning.joint_decoder import FactualJointModel
    x,c=scene();a,e=controlled_stale(x,15);model=StaleResidualAdapter(FactualJointModel(d=16,modes=3,neighbors=4));p=model(a,c,e);y=p['xy'][:,0].detach();valid=torch.ones_like(y[...,0],dtype=torch.bool)
    z=physical_missingness_diagnostics(x,a,e,y,valid,p,p);assert z['all']['actors']==1 and z['all']['knots']==3
    assert z['all']['cv_error_sum']==pytest.approx(z['all']['ca_error_sum']) and z['all']['base_error_sum']==z['all']['adapter_error_sum']
