import copy,sys,json,os
from pathlib import Path
import pytest,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.planning_coverage import signature,minimum_cover,select_verified
from reconcile_world_heads import tilt
from probe_wait_context import context_examples,average_precision
from run_parallel_acceptance import Job,execute_graph

def row(h,va,vb,ma=1.):
    return dict(history=h,policies={p:dict(verdict=v,margin=ma if v=='PASS' else None,completion=4 if v=='PASS' else None) for p,v in [('a',va),('b',vb)]})

def test_policy_coverage_keeps_rare_world_and_unknown():
    r={'x':row(('s','x'),'PASS','FAIL'),'xcopy':row(('s','x'),'PASS','FAIL'),'rare':row(('s','r'),'FAIL','PASS')}
    q=minimum_cover(r);assert q['selected']==['x','rare'];assert signature(r,q['selected'])==signature(r,r)
    assert select_verified(r,['x','xcopy','rare'],['a','b'],budget=1)['status']=='UNKNOWN_BUDGET';assert select_verified(r,['x','xcopy','rare'],['a','b'])['status']=='INFEASIBLE_FINITE'
    r['rare']['policies']['a']['verdict']='UNKNOWN';assert select_verified(r,['x','xcopy','rare'],['a','b'])['status']=='UNKNOWN'

def test_policy_coverage_preserves_positive_margin_and_history():
    r={'a':row(('s','x'),'PASS','FAIL',2.),'b':row(('s','x'),'PASS','FAIL',1.),'c':row(('s','y'),'PASS','FAIL',1.)};q=minimum_cover(r);assert set(q['selected'])=={'b','c'}

def test_head_tilt_mass_and_structural_support():
    p=[.5,.5];m=np.array([[0,0],[1,1]]);heads=[[.01,.01,.98],[.6,.4,0.]];w,missing=tilt(p,m,heads,0);assert np.allclose(w,p) and missing[0]==pytest.approx(.98)
    w,_=tilt(p,m,heads,1);assert w.sum()==pytest.approx(1) and (w>0).all()
    with pytest.raises(ValueError):tilt([1,0],m,heads,1)

def test_tied_ap_and_context_future_invariance():
    assert average_precision([True,False],[.5,.5])==pytest.approx(.5)
    h=[[[0,0,0,1,0,0,4,2,-1,1],[0,0,0,1,0,0,4,2,0,1]],[[10,0,0,1,1,0,4,2,-1,1],[10,0,0,1,1,0,4,2,0,1]]]
    r=dict(scenario_id='s',source_digest='d',actor_ids=['f','e'],ego_id='e',inputs=dict(history=h,category=[[1,0,0,0,0]]*2,forecast_dt=[i*.1 for i in range(1,31)],map=[]),targets=dict(xy=[[[0,0]]*30,[[10,0]]*30],valid=[[True]*30]*2));a=context_examples(r);q=copy.deepcopy(r);q['targets']['xy'][1]=[[100,100]]*30;assert context_examples(q)[0]['ctx']==a[0]['ctx']

def test_parallel_failures_block_only_dependents(tmp_path):
    py=sys.executable;jobs={'bad':Job((py,'-c','raise SystemExit(3)')),'blocked':Job((py,'-c','pass'),('bad',)),'independent':Job((py,'-c','pass')),'missing':Job((py,'-c','pass'),inputs=(tmp_path/'no',))};r=execute_graph(jobs,tmp_path/'dag',tmp_path,2);assert r['jobs']['bad']['status']=='FAILED';assert r['jobs']['blocked']['status']=='BLOCKED_DEPENDENCY';assert r['jobs']['independent']['status']=='PASS_SCOPED_JOB';assert r['jobs']['missing']['status']=='BLOCKED_INPUT';assert not r['full_joint_training_allowed']

def test_native_observation_malformed_and_copy(tmp_path):
    from rampd_core.curved_branch_reference import run
    from rampd_core.curved_execution import Execution
    from rampd_core.safe_continuation import SCExecutionError
    run(tmp_path/'curve');z=json.loads((tmp_path/'curve/certificates.json').read_text());x=Execution(z,[0,0,0,2,0,0]);x.next_control();snapshot=x.pending;snapshot['endpoint'][0]=[-100,100];assert x.pending['endpoint'][0]!=snapshot['endpoint'][0]
    with pytest.raises(SCExecutionError):x.observe('bad',[2,0,0,2,0,0],'upper')
    assert x.failed
    with pytest.raises(SCExecutionError):x.observe(1,[2,0,0,2,0,0],'upper')
