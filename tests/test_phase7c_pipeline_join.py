import os,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core import budgeted_refinement as br


def test_stage_reuse_budget_accounting(monkeypatch):
    seen=[]
    def fake(*args,**kw):
        seen.append(kw)
        return dict(status='UNKNOWN',checks=2,integrations=3,elapsed_s=0.,soft_budget_overrun=False,completion_certified=False,expansion=None)
    monkeypatch.setattr(br,'search',fake)
    r=br.refine_under_budget({},[],['w'],0,[],seconds=10,max_checks=10,max_integrations=15,reuse_fine=True,coarse_max_checks=4,proposer=lambda *a:pytest.fail('not dispatched in mock'))
    assert [k['max_checks'] for k in seen]==[4,8]
    assert [k['max_integrations'] for k in seen]==[15,12]
    assert seen[1]['stop_when_no_bundle'] and callable(seen[1]['expand_bank'])
    assert r['checks']==4 and r['integrations']==6 and not r['completion_certified']


def native():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    from rampd_core.multistage_resource_planner import search
    t,b=task_and_bank();return t,b,INITIAL,search


def test_mixed_bank_real_native_pass_reuse():
    t,b,x,search=native();w=tuple(t['worlds']);calls=[]
    def add(*args):calls.append(args);return dict(paths=[b[4],b[3]],checks=0,integrations=0)
    r=search(t,x,w,0,[b[3]],first=True,soft_seconds=20,max_checks=12,expand_bank=add)
    assert r['completion_certified'] and len(calls)==1
    assert r['expansion']['prior_pass_cells']==2 and r['expansion']['new_paths']==1
    assert r['checks']==10 and r['integrations']==10
    assert {q['path'] for q in r['policy'].values()}=={b[3],b[4]}
    assert len({(q['world'],q['path']) for q in r['records']})==len(r['records'])


def test_expansion_not_called_when_initial_bank_certifies():
    t,b,x,search=native()
    r=search(t,x,tuple(t['worlds']),0,[b[3],b[4]],first=True,soft_seconds=20,expand_bank=lambda *a:pytest.fail('already certified'))
    assert r['completion_certified'] and r['expansion'] is None


def test_expansion_invalid_accounting_rejected():
    t,b,x,search=native()
    with pytest.raises(ValueError,match='proposal work budget'):
        search(t,x,tuple(t['worlds']),0,[],first=True,soft_seconds=20,max_checks=8,expand_bank=lambda *a:dict(paths=[b[3]],checks=9,integrations=0))


def test_no_expansion_zero_budget():
    t,b,x,search=native()
    r=search(t,x,tuple(t['worlds']),0,[],first=True,soft_seconds=0,expand_bank=lambda *a:pytest.fail('no time'))
    assert not r['completion_certified'] and r['checks']==0


def test_declared_task_dependency_not_local_window():
    from probe_task_dependency import run
    r=run()['cases']
    assert r['clear']['viable'] and not r['downstream_blocked']['viable']
    assert r['early_receipt']['viable'] and not r['late_receipt']['viable']
    assert r['late_with_detour']['viable'] and 'DETOUR' in next(iter(r['late_with_detour']['root_actions'].values()))


def test_policy_quality_resolution_scope():
    from rampd_core.multistage_resource_planner import policy_resolution
    def c(step):return {'options':{'max_step_s':step}}
    assert policy_resolution({'w':{'certificates':[c(.0078125),c(.0078125)]}})==.0078125
    with pytest.raises(ValueError):policy_resolution({'w':{'certificates':[c(.0078125),c(.03125)]}})


def test_unobserved_actor_support_fail_closed():
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.public_task_support import bind_public_task
    t,_=task_and_bank();rows=[dict(id='ego',source_time_s=0,received_time_s=0,actor=dict(id='ego',state=[0.,0.,0.,0.,0.,4.,2.]))]
    kw=dict(cutoff=0,roster=('ego','entrant'),roster_complete=True,ego_id='ego',frame='DECLARED_TASK_LOCAL_METRES')
    assert bind_public_task(t,rows,{},**kw)['task'] is None
    z={'entrant':dict(obstacle=[[5.,6.],[-3.,3.]],valid_from=0,valid_until=6,basis='DECLARED_WHOLE_HORIZON_FOOTPRINT_OUTER')}
    r=bind_public_task(t,rows,{},**kw,unobserved_outer=z);assert all(w['obstacles']==[dict(obstacle=z['entrant']['obstacle'],public_actor='entrant')] for w in r['task']['worlds'].values())
    assert bind_public_task(t,rows,{},**(kw|{'roster_complete':False}),unobserved_outer=z)['task'] is None
    with pytest.raises(ValueError):bind_public_task(t,rows,{},**kw,unobserved_outer={'entrant':dict(z['entrant'],valid_until=5)})


def test_dynamic_mixed_bank_native():
    _,_,x,search=native()
    from probe_dynamic_task_value import families
    _,t,b=next(families(True))
    r=search(t,x,tuple(t['worlds']),0,[b[3]],first=True,soft_seconds=20,max_checks=12,expand_bank=lambda *a:dict(paths=[b[4]],checks=0,integrations=0))
    assert r['completion_certified'] and r['expansion']['prior_pass_cells']==2 and r['checks']==10 and r['integrations']==10
