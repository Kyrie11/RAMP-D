from pathlib import Path
from copy import deepcopy
from fractions import Fraction as Q
import pytest,torch
from rampd_core.datasets.resource_evidence import sample_occupied,swept_clear,candidate_availability
from rampd_core.datasets.persistent_prior import fit_factorized,probability
from rampd_core.datasets.joint_response_reference import rollout,IDS
from rampd_core.restricted_sc_chain import replay_policy,WORLDS
from rampd_core.continuous_corridor_reference import solve
from rampd_core.learning.world_context import ClosureHypothesis,RegionContext

def test_resource_unknown_and_exclusive_candidate():
    assert sample_occupied({'a':False},roster_complete=False) is None
    assert sample_occupied({'a':True,'b':None},roster_complete=False) is True
    assert sample_occupied({},roster_complete=True) is False
    assert swept_clear({'a':[],'b':None},0,1,roster_complete=True) is None
    assert swept_clear({'a':[('1','2')]},0,1,roster_complete=True) is False
    assert swept_clear({'a':[]},0,1,roster_complete=True) is True
    assert candidate_availability(competing_clear=True,permission=None,continuous_candidate_safe=True,task_tail=True) is None
    assert candidate_availability(competing_clear=True,permission=False,continuous_candidate_safe=True,task_tail=True) is False
    assert candidate_availability(competing_clear=True,permission=True,continuous_candidate_safe=True,task_tail=True) is True

def test_replay_requires_all_public_children_and_rank():
    r=solve(WORLDS);p=r['policy'];t,n=replay_policy(p,WORLDS);assert len(t)==2 and len(n)==8
    bad=deepcopy(p);node=next(iter(bad.values()))
    while node['action']=='WAIT' and len(node['branches'])==1:node=next(iter(node['branches'].values()))
    node['branches'].pop(next(iter(node['branches'])))
    with pytest.raises(ValueError,match='public successors'):replay_policy(bad,WORLDS)
    bad=deepcopy(p);root=next(iter(bad.values()));next(iter(root['branches'].values()))['rank']=root['rank']
    with pytest.raises(ValueError,match='rank'):replay_policy(bad,WORLDS)

def test_persistent_prior_positive_declared_unseen_value():
    r=[rollout(family=0,wait=0,ack=1,release=(0,0,0,0),reaction=(0,0,1,2),steps=120)]
    p=fit_factorized(r,{i:range(4) for i in IDS[1:]});assert probability(p,dict.fromkeys(IDS[1:],3))>0 and probability(p,dict.fromkeys(IDS[1:],4)) is None and p['support_complete'] is False

def test_planned_receipt_independent_of_actual_effectivity():
    worlds=[ClosureHypothesis('early',.1,1.,0.,planned_on=.1,planned_off=.8,receipt_at=.2),ClosureHypothesis('late',.6,1.,0.,planned_on=.1,planned_off=.8,receipt_at=.2)]
    ctx=RegionContext(scene_id='s',actor_ids=('e',),cutoff=0.,polygon=[(0,-1),(3,-1),(3,1),(0,1)],worlds=worlds,heading=torch.tensor([[[1.,0.]]]),actor_mask=torch.ones(1,1,dtype=torch.bool),dimensions=torch.tensor([[[2.,1.]]]))
    p=torch.tensor([[[[-4.,0.]],[[-4.,0.]]]]);v=torch.zeros_like(p)
    for h in range(4):
        req=dict(scene_id='s',actor_ids=('e',),world_ids=('early','late'),cutoff=0.,step=h,interval_start_s=h/10);_,z,m=ctx(req,p,v);assert torch.equal(z[:,0],z[:,1])
    assert ctx.audit[-1]['worlds'][0]['actual_restriction'] and not ctx.audit[-1]['worlds'][1]['actual_restriction']

def test_restricted_native_replay_if_library_supplied(tmp_path):
    import os
    from rampd_core.restricted_sc_chain import run_chain
    # No generated certificates are bundled with the source release.
    source=os.environ.get('RAMPD_RESTRICTED_SOURCE')
    certs=os.environ.get('RAMPD_RESTRICTED_CERTS')
    if not source or not certs: pytest.skip('explicit Native replay inputs required')
    import json
    r=run_chain(source,certs);assert r['root_rank']==6 and r['viability_restricted_positive'] and not r['formal_sc']
    raw=json.loads(Path(source).read_text());root=next(iter(raw['full_support']['policy'].values()));root['branches'].clear()
    bad=tmp_path/'bad.json';bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='public successors'):run_chain(bad,certs)
