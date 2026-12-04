import copy,sys
from pathlib import Path
import pytest
import torch
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.learning.gradient_contract import audited_step
from rampd_core.learning.supervision_objectives import Term
from rampd_core.public_frame_contract import update_declared_observation_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_resource_grid_search import search
from probe_protocol_diversity import trace,verify

def case():
    W=[]
    for a in ('A','B'):
        W.append(dict(id=a,observations=['S','S',a,'S','S','S','S'],routes={a:[dict(resource=a+'1',open=0,close=4,offset=0,duration=1),dict(resource=a+'2',open=0,close=6,offset=2,duration=1)]}))
    return W

def test_full_history_no_forgetting_and_grid_bound():
    W=case();r=solve_resource_game(W,6);assert r['viability']==1 and r['deferral_grid']==3 and r['earliest_robust_completion']==5
    assert r['guaranteed_sep_within_grid']==2
    # Both observations become S again but complete histories remain distinct.
    assert len(solve_resource_game(W,6,start=3)['root_actions'])==2
    W[1]['observations']=['S']*7;W[0]['observations']=['S']*7
    assert solve_resource_game(W,6)['viability']==0

def test_search_requires_full_verifier_roster_and_no_optimistic_authorization():
    W=case();r=search(W,6,['A','B']);assert r['status']=='FINITE_OPTIMAL' and r['completion']==5
    assert search(W,6,['A','B'],budget=0)['status']=='UNKNOWN'
    with pytest.raises(ValueError):search(W,6,['A'])
    with pytest.raises(ValueError):search(W,6,['A','A'])

def test_same_route_cannot_mean_different_resources():
    W=case();W[1]['routes']['A']=copy.deepcopy(W[1]['routes']['B'])
    with pytest.raises(ValueError):solve_resource_game(W,6)

def test_protocol_replay_tamper():
    rows=trace(81001);verify(rows);rows[5]['targets']['command']['version']=999
    with pytest.raises(ValueError):verify(rows)

def test_gradient_protects_primary_on_shared_only():
    net=torch.nn.Linear(1,1,bias=False);net.weight.data.fill_(1);opt=torch.optim.SGD(net.parameters(),lr=.1);z=net(torch.ones(1,1)).sum()
    r=audited_step(net,opt,{'primary':Term(z,1,'p'),'aux':Term(-2*z,1,'a')},shared=list(net.parameters()),routing='protect_primary')
    assert r['cosines']['primary|aux']==-1 and net.weight.item()==pytest.approx(.9)

def test_reject_string_observation_relation():
    with pytest.raises(ValueError):update_declared_observation_support(['a'],{'a':'abc'},'b',channel_observed=True)
