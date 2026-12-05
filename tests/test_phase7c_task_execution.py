import copy,itertools,random
import pytest
from rampd_core.learning.resource_sequence_contract import sequence_receipt,compare_release
from rampd_core.learning.public_track_inputs import delivered_track_frames,build_track_inputs
from rampd_core.learning.multistage_search_value import minimum_bundle,discovery_targets,budget_selector


def test_sequence_contract_exhaustive():
    for b in itertools.product((None,False,True),repeat=6):
        completions=list(itertools.product(*[(False,True) if x is None else (x,) for x in b]));r=sequence_receipt(b)
        def exits(x):return [j for j,(a,c) in enumerate(zip(x,x[1:]),1) if a and not c]
        def enters(x):return [j for j,(a,c) in enumerate(zip(x,x[1:]),1) if not a and c]
        assert r['first_exit_allowed']==sorted({next(iter(exits(x)),0) for x in completions})
        assert r['first_enter_allowed']==sorted({next(iter(enters(x)),0) for x in completions})
        assert r['last_exit_if_end_clear']==sorted({max(exits(x),default=0) for x in completions if not x[-1]})
        assert r['reentry_allowed']==sorted({any(e<i for e in exits(x) for i in enters(x)) for x in completions})
        assert r['clear_suffix_lower']==[all(not any(x[j:]) for x in completions) for j in range(6)]
        assert r['clear_suffix_upper']==[any(not any(x[j:]) for x in completions) for j in range(6)]
        assert r['occupied_samples_lower']==min(map(sum,completions)) and r['occupied_samples_upper']==max(map(sum,completions))
    r=compare_release([True,False,True,False],[True,False,False,False]);assert r['first_exit_error_allowed']==['MATCHED_BIN'] and r['true_reentry_allowed']==[True] and r['false_clear_suffix_definite']==2
    assert compare_release([True,True,False],[True,False,False])['first_exit_error_allowed']==['EARLY']
    assert compare_release([True,False],[True,True])['first_exit_error_allowed']==['MISSED_EXIT']


def test_public_packet_delivery_no_future_or_stale_anchor():
    def actor(i,x):return dict(id=i,category='vehicle',state=[x,0.,0.,0.,0.,4.,2.])
    def packet(i,t,r,x,ch):return dict(source_time_s=t,received_time_s=r,actor=actor(i,x),channel=ch)
    packets=[packet('ego',0.,0.,0.,'EGO_LOCALIZATION'),packet('ego',.1,.1,0.,'EGO_LOCALIZATION'),packet('ego',.2,.2,0.,'EGO_LOCALIZATION'),packet('other',0.,.1,2.,'TRACK_MEASUREMENT'),packet('other',.1,.3,3.,'TRACK_MEASUREMENT'),packet('other',.2,.4,99.,'TRACK_MEASUREMENT')]
    f=delivered_track_frames(packets,.2,ego_id='ego');maps=[dict(id='lane',kind='lane',start=[0.,0.],end=[10.,0.],successors=0,predecessors=0)];x,r=build_track_inputs(f,'ego',maps,mode='TRACKED_PUBLIC',cutoff_time_s=.2,history_steps=3)
    assert r['actor_ids']==['ego'] and r['stale_tracks'][0]['last_state'][0]==2. and r['stale_tracks'][0]['age_s']==.2 and not r['support_update_allowed']
    assert f==delivered_track_frames([z for z in packets if z['received_time_s']<=.2],.2,ego_id='ego')
    with pytest.raises(ValueError):delivered_track_frames(packets+[packet('other',.2,.2,99.,'ORACLE')],.2,ego_id='ego')
    with pytest.raises(ValueError):delivered_track_frames(packets+[packet('other',0.,.1,4.,'TRACK_MEASUREMENT')],.2,ego_id='ego')


def test_multistage_bundle_exact_vs_cartesian():
    r=random.Random(17);worlds=['a','b','c','d'];t=dict(horizon=3,worlds={w:dict(observations=[str(i//2),w,'SILENCE']) for i,w in enumerate(worlds)})
    bank=list(itertools.product(((0.,0.),(1.,0.)),repeat=3));valid=0
    for _ in range(150):
        costs={(w,p):r.randint(0,5) for w in worlds for p in bank if r.random()<.45};m=minimum_bundle(t,worlds,costs)
        cand=[]
        for ps in itertools.product(*[[p for p in bank if (w,p) in costs] for w in worlds]):
            if any(ps[i][k]!=ps[j][k] and t['worlds'][w]['observations'][:k]==t['worlds'][v]['observations'][:k] for i,w in enumerate(worlds) for j,v in enumerate(worlds) for k in range(3)):continue
            cand.append(sum(costs[w,p] for w,p in zip(worlds,ps)))
        assert (m is None)==(not cand)
        if cand:assert m[0]==min(cand);valid+=1
    assert valid>0


def test_discovery_targets_no_fake_physical_negative():
    t=dict(horizon=2,worlds={w:dict(observations=[w,'SILENCE']) for w in ('a','b')});p=((0.,0.),(1.,0.));q=((0.,0.),(-1.,0.));v={('a',p):'PASS',('a',q):'UNKNOWN',('b',p):'FAIL',('b',q):'PASS'}
    n,y=discovery_targets(t,('a','b'),v,{('a',p)});assert n==1 and y['b',q]['certificate_after'] and y['a',q]['verifier_status']=='UNKNOWN' and y['a',q]['discovery_progress']==0
    assert budget_selector(t,('a','b'),{k:1. for k in v})(tuple(c for c in v if c!=('a',p)),(('a',p,'PASS'),)) in v


def _native():
    import os,sys
    from pathlib import Path
    if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_native_multistage_task_scope():
    _native()
    from rampd_core.multistage_resource_planner import search,ResourceExecution,verify_candidate,check_public,synthesize
    from rampd_core.curved_branch_reference import INITIAL,generate
    from probe_multistage_velocity_planner import task_and_bank
    t,bank=task_and_bank();w=tuple(t['worlds']);r=search(t,INITIAL,w,0,bank,first=False);assert r['completion_certified'];ps={k:v['path'] for k,v in r['policy'].items()};assert len(set(ps.values()))==2 and all(p[:2]==ps[w[0]][:2] for p in ps.values())
    # Restricted public tree: later branch cannot choose early action.
    late=copy.deepcopy(t)
    for z in late['worlds'].values():z['observations'][1]='SILENCE'
    with pytest.raises(ValueError):check_public(late,w,ps,0)
    assert not search(late,INITIAL,w,0,bank,first=False)['completion_certified']
    with pytest.raises(ValueError):search(t,INITIAL,w[1:],0,bank)
    assert search(t,INITIAL,w,0,bank,max_integrations=0)['integrations']==0
    no=search(t,INITIAL,w,0,bank,soft_seconds=0.);assert no['policy'] is None and no['checks']==0
    safety=search(t,INITIAL,w,0,[bank[2]],allow_safety_only=True);assert safety['status']=='CERTIFIED_SAFETY_ONLY_1S' and not safety['completion_certified'] and safety['policy'] is None
    # Physical path certified but velocity goal provably disjoint: no silent relaxation.
    wrong=copy.deepcopy(t);wrong['goal'][3]=[2.5,2.7];p=ps[w[0]];res=verify_candidate(wrong,INITIAL,p,generate(INITIAL,p),w[0]);assert res['physical_prefix_certified'] and res['status']=='FAIL' and res['terminal_axes'][3]['disjoint'] and not res['terminal_accepted']


def test_native_multistage_synthesis_objective_vs_cartesian():
    _native()
    from rampd_core.multistage_resource_planner import synthesize
    from probe_multistage_velocity_planner import task_and_bank
    t,bank=task_and_bank();ws=tuple(t['worlds']);r=random.Random(41)
    for _ in range(80):
        paths=[(w,p,r.randint(0,6),r.randint(0,8)) for w in ws for p in bank if r.random()<.6];T={(w,p):(m,c) for w,p,m,c in paths};expected=[]
        for ps in itertools.product(*[[p for p in bank if (w,p) in T] for w in ws]):
            if any(ps[i][k]!=ps[j][k] and t['worlds'][w]['observations'][:k]==t['worlds'][v]['observations'][:k] for i,w in enumerate(ws) for j,v in enumerate(ws) for k in range(t['horizon'])):continue
            expected.append((min(T[w,p][0] for w,p in zip(ws,ps)),max(T[w,p][1] for w,p in zip(ws,ps))))
        z=synthesize(t,ws,paths,epsilon=1.)
        assert (z is None)==(not expected)
        if expected:
            best=max(m for m,c in expected);assert z['best_margin']==best and z['cost']==min(c for m,c in expected if m>=best-1)
