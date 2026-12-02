import numpy as np
import pytest
from fractions import Fraction as Q
from rampd_core.learning.response_distribution_review import distribution_review
from rampd_core.datasets.residual_posterior import posterior_bounds
from rampd_core.sc_critical_teacher import witness_roles,rank_coverage


def test_partial_scores_and_mixture():
    p=np.array([[.7,.2,.1],[.3,.3,.4],[.2,.4,.4]])
    a=np.array([[1,0,0],[0,1,1],[1,0,1]],dtype=bool)
    r=distribution_review(p,a)
    assert r['support_nll']==pytest.approx(-np.log([.7,.7,.6]).mean())
    assert r['horizon_brier_bounds']['lower']==pytest.approx((.3**2+.3**2+.2**2)/3)
    assert r['horizon_brier_bounds']['upper']==pytest.approx((.3**2+.3**2+.8**2)/3)
    assert r['ambiguous_first_bin']==2
    assert r['horizon_brier_bounds']['ambiguous']==1
    with pytest.raises(ValueError):distribution_review(p*2,a)


def test_residual_bayes_not_condition_away():
    r=posterior_bounds({'a':'.4','b':'.3'},{'a':'.5','b':'0'},'.3')
    assert r['world_bounds']['a']==(Q(2,5),Q(1))
    assert r['world_bounds']['b']==(Q(0),Q(0))
    assert r['residual_bounds']==(Q(0),Q(3,5))
    assert r['hard_support_unchanged']
    assert posterior_bounds({'a':'.4'},{'a':0},'.6')['status']=='UNKNOWN_ZERO_LOWER_EVIDENCE'
    with pytest.raises(ValueError):posterior_bounds({'a':'.4'},{'a':1},'.7')


def test_critical_ties_and_roles():
    def row(v,m=None,t=None,h=('silence',)):
        return dict(history=h,policies={'p':dict(verdict=v,margin=m,completion=t)})
    rows={'a':row('PASS',2,3),'a_copy':row('PASS',2,3),'b':row('PASS',1,4),'c':row('FAIL'),'d':row('UNKNOWN',h=('other',))}
    q=witness_roles(rows)
    assert any(x['role']=='best_certified_margin' and x['witnesses']==['a','a_copy'] for x in q['tokens'])
    assert rank_coverage(q,['a_copy','b','c','d','a'],4)['all_tokens_covered']
    assert not rank_coverage(q,['a_copy','b','c','d','a'],2)['all_tokens_covered']
    assert rank_coverage(q,['a_copy','b','c','d','a'],2)['roles']['blocker']['recall']==0


def test_protected_history_no_evidence_and_causality():
    import torch
    from rampd_core.learning.response_hazard import ResponseHazard
    from rampd_core.learning.reversible_response import ProtectedHistoryResponse
    torch.manual_seed(7);hist=ResponseHazard(4);m=ProtectedHistoryResponse(hist,3,2);x=torch.randn(2,3);d=torch.randn(2,5,2)
    t=torch.arange(5,dtype=x.dtype)[None,:,None]/5;z=hist(torch.cat((x[:,None,:].expand(-1,5,-1),t.expand(2,-1,-1)),dim=-1))
    assert torch.equal(m(x,d),z)
    torch.nn.init.ones_(m.residual.weight)
    assert torch.equal(m(x,torch.zeros_like(d)),z)
    before=m(x,d);d[:,3:]+=2;after=m(x,d)
    assert torch.equal(before[:,:3],after[:,:3]);assert not torch.equal(before[:,3:],after[:,3:])
    assert all(not p.requires_grad for p in m.history.parameters())


def test_raw_replay_sample(tmp_path,monkeypatch):
    import sys,json
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import export_response_contract_sample as export
    import replay_response_sample_raw as replay
    from test_phase7bc_response_path import record
    rs=[record('a','training'),record('b','validation')];p=tmp_path/'manifest.json';p.write_text(json.dumps({'records':[dict(scenario_id=r['scene']['manifest']['scenario_id'],split=r['scene']['manifest']['split']) for r in rs]}))
    for m in (export,replay):
        monkeypatch.setattr(m,'validate_manifest',lambda m:None);monkeypatch.setattr(m,'stream_records',lambda m,selected_ids:iter(r for r in rs if r['scene']['manifest']['scenario_id'] in selected_ids))
    monkeypatch.setattr(export,'write_sample',lambda row,r,path:path.write_bytes(b'test'))
    out=tmp_path/'sample';export.run(p,out,1,10);result=replay.run(p,out,10)
    assert result['counts']['response_rows']==4 and result['counts']['sampled_contacts_checked']==186


def test_declared_queue_and_pcgrad():
    import sys,torch
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from probe_learned_queue_rollout import simulate
    from probe_task_gradient_routes import pcgrad
    u=np.zeros((80,2));a=simulate(lambda fs:[1.,1.],u,0);b=simulate(lambda fs:[1.,1.],u,4)
    assert a['start']==[0,1,2] and b['start']==[4,5,6]
    assert [y-x for x,y in zip(a['entry'],b['entry'])]==[4,4,4]
    assert torch.allclose(pcgrad([torch.tensor([1.,0.]),torch.tensor([-1.,1.])],[[1],[0]]),torch.tensor([.5,1.5]))


def test_learned_critical_ranker_full_roster():
    import torch
    from rampd_core.learning.sc_critical_ranker import CriticalRoleScorer,role_membership_loss,rank_expected_coverage
    model=CriticalRoleScorer(3,2);logit=model(torch.randn(4,3),torch.randn(3,2));mask=torch.ones(4,3,dtype=torch.bool);labels=torch.zeros_like(mask);labels[:2,0]=True;loss,n=role_membership_loss(logit,labels,mask);loss.backward();assert n==12 and any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    r=rank_expected_coverage(['a','b','c'],[[.9,.1],[.85,.1],[.1,.9]],mandatory=['a']);assert r['order']==['a','c','b'] and r['hard_support']==['a','b','c']
