import copy,sys
from pathlib import Path
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.response_four_layer import configs,episodes,pair_row,path_targets,source_runs
from rampd_core.datasets.joint_response_reference import rollout
from rampd_core.learning.conditional_rea_response import ConditionalREAResponse,features
from rampd_core.learning.response_hazard import support_nll
from train_four_layer_response import empirical_table,episode_data,mean


def test_eligibility_episode_and_censoring():
    c=configs(0)[2];r=rollout(**c,wait=0);es=list(episodes(r));assert es
    for e in es:
        assert len(e['target'])==e['observed_risk_steps'] and sum(e['target'])<=1
        assert e['target'][-1]==1 if e['first_move_tick'] is not None else not any(e['target'])
        assert all(len(x)==9 for x in e['at_risk_features']) and not e['online_allowed']
    e=next(e for e in es if e['observed_risk_steps']>1)
    cut=e['cutoff_tick']+1;short=copy.deepcopy(r);short['frames']=short['frames'][:cut]
    z=next(x for x in episodes(short) if x['actor_id']==e['actor_id'] and x['cutoff_tick']==e['cutoff_tick'])
    assert z['first_move_tick'] is None and z['target']==[0] and z['termination']=='HORIZON_END'
    logits=torch.tensor([[.3]],requires_grad=True);nll,n=support_nll(logits,torch.tensor([[True,False]]));assert n==1 and torch.allclose(nll,torch.nn.functional.softplus(logits).mean());nll.backward();assert logits.grad.item()>0


def test_pair_scope_and_world_handoff():
    c=configs(7)[0];a=rollout(**c,wait=0);b=rollout(**c,wait=8);p=pair_row(a,b)
    assert p['split']=='validation' and not p['model_training_allowed'] and not p['external_event_mask']
    assert len(p['motion_delta'])==119 and len(p['motion_delta'][0])==3
    assert p['motion_delta'][0]==[y-x for x,y in zip(p['arms'][0][0]['progress'][1:],p['arms'][1][0]['progress'][1:])]
    with pytest.raises(ValueError):pair_row(a,rollout(**configs(7)[1],wait=8))
    a['frames'][1]['state']['a']+=1
    with pytest.raises(ValueError,match='handoff'):path_targets(a)


def test_propose_all_hypotheses_and_shared_prior():
    m=ConditionalREAResponse();x=m.propose(6,0,policy='exact');y=m.propose(6,8,policy='exact')
    assert len(x['worlds'])==len(y['worlds'])==24
    assert [w['hypothesis'] for w in x['worlds']]==[w['hypothesis'] for w in y['worlds']]
    assert [w['weight'] for w in x['worlds']]==[w['weight'] for w in y['worlds']]
    assert abs(sum(w['weight'] for w in x['worlds'])-1)<1e-6 and x['hard_support_unchanged'] and x['real_world_residual'] is None
    with pytest.raises(ValueError):m.propose(6,3)
    with pytest.raises(ValueError):features([0.]*10,1,0)


def test_hazard_gradient_and_public_prior_gradient():
    m=ConditionalREAResponse();es=list(episodes(rollout(**configs(0)[0],wait=0)));x,y=episode_data(es);p=m(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(p,y);loss.backward();assert any(t.grad is not None and t.grad.abs().sum()>0 for t in m.hazard.parameters());table,count=empirical_table(es);assert (table>0).all() and (table<1).all() and count.sum()==2*len(y)
    m.zero_grad();w=m.weights(m.public_input(0)[None]);z=mean(torch.arange(24.).reshape(1,1,24,1),w);z.sum().backward();assert any(t.grad is not None and t.grad.abs().sum()>0 for t in m.world_prior.parameters()) and all(t.grad is None for t in m.hazard.parameters())


def test_source_binding_rejects_wrong_receipt(tmp_path):
    p=tmp_path/'receipt.json';p.write_text('{}')
    with pytest.raises(ValueError,match='audit binding'):source_runs(tmp_path,p)


def test_factual_visual_real_cache_pipeline(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    from rampd_core.datasets.factual_dataset import prepare
    from visualize_four_layer_factual import run
    reader,decoder,m=fixture_source(tmp_path);p=tmp_path/'cache';prepare(m,p,**BASE,reader=reader,decoder=decoder,strict_geometry=True)
    q=run(p,tmp_path/'vis',1);assert q['counts']['training:scenes']==q['counts']['validation:scenes']==1;assert not q['training_allowed'];assert list((tmp_path/'vis').glob('*.png'))


def test_projected_pair_separates_interventions_and_masks():
    from test_incident_response import spec
    from rampd_core.datasets.incident_response import paired
    from rampd_core.datasets.projected_pair_contract import paired_labels
    p=paired(spec());a,b,n=paired_labels(p)
    assert a['external_event_invariance_mask'] and b['external_event_invariance_mask'] and not n['external_event_invariance_mask']
    assert n['marks'][0]['declared_event']['exists'] is False and n['marks'][0]['declared_event']['onset']['known'] is False
    assert all(not r['training_allowed'] and len(r['paired_position_delta_m'])==60 for r in (a,b,n))
    assert any(any(abs(x)>0 for x in row) for row in a['paired_position_delta_m'] if row is not None)
    assert all((d is not None)==m for d,m in zip(a['paired_position_delta_m'],a['paired_motion_mask']))
    p['runs']['B']['frames'][2]['state']['e'][0]+=1
    with pytest.raises(ValueError):paired_labels(p)
