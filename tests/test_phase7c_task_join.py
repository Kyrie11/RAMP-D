import sys,time,os
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.adaptive_bank_ranker import AdaptiveBankRanker

def test_adaptive_ranker_cache_and_expansion():
    from probe_multistage_velocity_planner import task_and_bank
    t,b=task_and_bank();ws=tuple(t['worlds']);calls=[]
    def score(ps,deadline):calls.append(tuple(ps));return {p:0. for p in ps},{}
    rank=AdaptiveBankRanker(t,ws,lambda w,p:0.,score,deadline=time.perf_counter()+30,cheap_checks=1)
    r=[(w,p) for w in ws for p in b[:2]];c=rank(r,[]);assert c in r and not calls
    r.remove(c);obs=[(*c,'UNKNOWN')];assert rank(r,obs) in r and len(calls)==1
    assert rank(r,obs) in r and len(calls)==1
    r.extend((w,b[2]) for w in ws);assert rank.expanded(r,obs) in r and calls[-1]==(b[2],)
    assert sum(len(x) for x in calls)==3

def test_adaptive_ranker_no_budget():
    from probe_multistage_velocity_planner import task_and_bank
    t,b=task_and_bank();ws=tuple(t['worlds']);r=[(w,b[0]) for w in ws]
    rank=AdaptiveBankRanker(t,ws,lambda w,p:0.,lambda *a:pytest.fail('late forecast'),deadline=time.perf_counter(),cheap_checks=0)
    assert rank.expanded(r,[]) in r and not rank.work

def test_return_history_activation_without_prediction_checkpoint():
    from probe_dynamic_task_value import families,forecast
    _,t,b=next(x for x in families(True) if x[0]=='return');a,_,_=forecast(t,b,None,'cv',0.,time.perf_counter()+60,prefix_v2=True,return_history=True);c,work,_=forecast(t,b,None,'cv',0.,time.perf_counter()+60,prefix_v2=True,return_history=True,history_on=True)
    assert set(a)==set(c)==set(b);assert all(c[p]['reentry_overlap_upper']>0 and c[p]['cooccupancy_fraction']==a[p]['cooccupancy_fraction'] and abs(c[p]['score']-a[p]['score']+.25)<1e-10 for p in b)
    assert not work['encoder_calls'] and work['resource_history']['support_update_allowed'] is False

def test_stage_selectors_separate(monkeypatch):
    from rampd_core import budgeted_refinement as br
    seen=[]
    def fake(*a,**kw):seen.append(kw);return dict(status='UNKNOWN',checks=0,integrations=0,elapsed_s=0.,soft_budget_overrun=False,completion_certified=False)
    monkeypatch.setattr(br,'search',fake);a,b,c=object(),object(),object();br.refine_under_budget({},[],['w'],0,[],seconds=10,selector=a,fine_selector=b,expanded_selector=c,reuse_fine=True,proposer=lambda *a:pytest.fail('mock does not call proposer'))
    assert seen[0]['selector'] is a and seen[1]['selector'] is b and seen[1]['expanded_selector'] is c

def test_expanded_selector_native():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL
    from rampd_core.multistage_resource_planner import search
    from rampd_core.learning.adaptive_bank_ranker import AdaptiveBankRanker
    t,b=task_and_bank();ws=tuple(t['worlds']);seen=[]
    def score(ps,end):seen.extend(ps);return {p:0. for p in ps},{}
    rank=AdaptiveBankRanker(t,ws,lambda w,p:0.,score,deadline=time.perf_counter()+20)
    r=search(t,INITIAL,ws,0,[b[3]],first=True,soft_seconds=20,max_checks=12,expand_bank=lambda *a:dict(paths=[b[4]],checks=0,integrations=0),expanded_selector=rank.expanded)
    assert r['completion_certified'] and r['expansion']['prior_pass_cells']==2 and b[4] in seen and r['checks']==10

def test_return_resource_blocker_not_physical_margin():
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    from probe_dynamic_task_value import families
    from rampd_core.curved_branch_reference import INITIAL,generate
    from rampd_core.multistage_resource_planner import verify_candidate
    _,t,b=next(x for x in families(True) if x[0]=='return');p=b[3];r=verify_candidate(t,INITIAL,p,generate(INITIAL,p),'0');ev=r['constraint_evidence']
    assert r['status']=='UNKNOWN' and r['terminal_accepted'] and all(v>0 for v in r['margin_components'].values())
    assert ev['unproven_slabs']['resource_capacity']>0 and not ev['unproven_slabs']['collision_separation'] and ev['resources']['r1']['capacity_unproven_slabs']>0

def test_clearance_proposal_public_and_exact_windows():
    from fractions import Fraction as Q
    from probe_dynamic_task_value import families
    from rampd_core.resource_clearance_proposal import common_clear_windows,clearance_paths
    from rampd_core.multistage_resource_planner import check_public
    _,t,b=next(x for x in families(True) if x[0]=='return')
    wins=common_clear_windows(t,('0','1'))
    assert wins['r1']==[(Q(19,16),Q(287,64))]
    assert wins['r2']==[(Q(89,32),Q(6))]
    q=clearance_paths(t,deadline=time.perf_counter()+30)
    assert q['status']=='PROPOSAL_ONLY' and len(q['paths'])==2
    assert q['paths'][0][:2]==q['paths'][1][:2]
    check_public(t,tuple(t['worlds']),{w:q['paths'][int(w)//2] for w in t['worlds']},0)
    assert clearance_paths(t,deadline=time.perf_counter()-1)['status']=='PROPOSAL_DEADLINE'

def test_clearance_proposal_rejects_unsupported_horizon():
    import copy
    from probe_dynamic_task_value import families
    from rampd_core.resource_clearance_proposal import clearance_paths
    _,t,_=next(x for x in families(True) if x[0]=='return');t=copy.deepcopy(t);t['horizon']=5
    with pytest.raises(ValueError):clearance_paths(t)
