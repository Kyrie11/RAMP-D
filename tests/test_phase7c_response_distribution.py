import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_response_distribution import trace,marks,sample_rollout,scores,public_partition
from rampd_core.datasets.response_four_layer import configs,episodes
from rampd_core.datasets.joint_response_reference import rollout


def test_probabilistic_path_and_pair_identity():
    c=configs(6)[0];noise=np.random.default_rng(7).random((120,3));
    def sample(w):return sample_rollout(c,w,lambda f,j,p:.2,noise)
    assert sample(0)==sample(0)
    a,b=[trace(rollout(**c,wait=w)) for w in (0,8)];r=scores([a,b],[[a,b]],119)
    assert r['draw_ADE_m']==r['command_paired_effect_Brier']==r['entry_Brier']==0
    assert r['exact_pair_path_fraction']==1
    d=trace(sample(0));assert d['motion'].shape==(119,3)
    with pytest.raises(ValueError):sample_rollout(c,0,lambda f,j,p:.2,np.ones((120,3)))


def test_unresolved_and_interrupted_declared_stress_not_new_truth():
    c=configs(0)[0];r=sample_rollout(c,0,lambda f,j,p:0.,np.zeros((120,3)))
    es=list(episodes(r));assert es and all(e['first_move_tick'] is None and not any(e['target']) for e in es)
    assert any(e['termination']=='HORIZON_END' for e in es)
    # Truncate after the first at-risk tick; only observed wait is valid.
    e=es[0];assert e['observed_risk_steps']>=1


def test_full_mark_uses_version_permit_all_actors():
    c=configs(6)[0];r=rollout(**c,wait=0);a=trace(r);b=trace(r)
    # Identical direction, changed version and non-Ego observation must not collapse.
    b['command'][0]=(999,b['command'][0][1]);assert marks(a,8)!=marks(b,8)
    assert scores([a,a],[[a,b]],8)['command_knot_error']>0
    r['frames'][-1]['occupancy']['e']=not r['frames'][-1]['occupancy']['e']
    with pytest.raises(ValueError):trace(r)


def test_public_proxy_partition_no_hidden_fields():
    rs=[rollout(**c,wait=0) for c in configs(6)]
    assert public_partition(rs,0)['mean_remaining_hypotheses']==24
    assert public_partition(rs,8)['mean_remaining_hypotheses']<=24
