import json,sys
from pathlib import Path
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.factual_dataset import prepare,file_sha
from rampd_core.learning.stale_residual_adapter import common_stale_cohort,controlled_stale
from export_frozen_factual_views import run as export_factual
from export_sumo_transition_views import pair_view
from export_task_bank_views import group_rows,bank_target,orders
from build_scoped_final_catalog import run as catalog


def test_full_factual_export_atomic_and_catalog(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    reader,decoder,m=fixture_source(tmp_path)
    cache=tmp_path/'cache';s=prepare(m,cache,**BASE,reader=reader,decoder=decoder,strict_geometry=True)
    out=tmp_path/'views';z=export_factual(cache,out,reader=reader,decoder=decoder)
    assert z['accepted']==len(s['accepted']) and z['raw_replay_counts']['coordinate_rows_checked']>0
    assert not z['auxiliary_training_allowed']
    for split in ('training','validation'):
        assert all(not r['auxiliary_training_allowed'] for r in map(json.loads,(out/(split+'.jsonl')).open()))
    c=catalog(tmp_path/'catalog.json',factual=out);assert not c['full_joint_training_allowed'] and not c['objectives']['causal']
    with pytest.raises(FileExistsError):export_factual(cache,out,reader=reader,decoder=decoder)
    # An unchanged cache with a changed raw record cannot silently pass.
    # mutate current coordinate as well, not just beyond horizon
    def changed(raw):
        x=decoder(raw);x.tracks[1].states[x.current_time_index].center_x+=1;return x
    with pytest.raises(ValueError,match='full feature replay mismatch'):export_factual(cache,tmp_path/'bad',reader=reader,decoder=changed)
    assert not (tmp_path/'bad').exists()
    with (out/'training.jsonl').open('a') as f:f.write('\n')
    with pytest.raises((ValueError,json.JSONDecodeError)):catalog(tmp_path/'invalid.json',factual=out)


def test_sumo_observed_motion_not_eligibility():
    a=np.array([[[12.7,0],[5.5,0],[-1.7,0]],[[12.7,0],[5.54,.4],[-1.7,0]],[[12.7,0],[5.54,0],[-1.7,0]]]);b=a.copy();L=4.5;lo,hi=5,8
    occ=(a[:,:,0]+L/2>=lo)&(a[:,:,0]-L/2<=hi)
    r=dict(dt=.1,vehicle_length_m=L,min_gap_m=2.5,seed=1,digest='x',source_hashes={},intervention={},history=None,region={'interval_m':[lo,hi]},arms={k:{'sampled_occupancy':{i:occ[:,j].tolist() for j,i in enumerate(('ego','B','C'))}} for k in ('A','B')})
    z,c=pair_view(r,{'min_gap_m':2.5},{'A':a,'B':b},'training');assert c['up']==2 and c['down']==2 and z['min_gap_bound_in_pair'];assert 'legal_eligibility' in z['unavailable'] and not z['training_allowed']
    bad=a.copy();bad[1,1,0]+=1
    with pytest.raises(ValueError,match='semiimplicit'):pair_view(r,{'min_gap_m':2.5},{'A':bad,'B':b},'training')


def task_rows(y):
    return [dict(scope='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES',formal_sc=False,viability=v,general_deferral=None,split='validation',family=0,binding=str(i),receipt=2,deadline=4,choices=[c,c],inputs=[.5,.5,.8,float(c=='upper'),float(c=='upper'),.1,.2,.3,.4],margin_components=[None,None]) for i,(v,c) in enumerate(zip(y,('upper','lower')))]


def test_candidate_bank_unknown_and_scope():
    for y,t in [([0,0],0),([0,-1],-1),([1,-1],1)]:
        g=next(iter(group_rows(task_rows(y)).values()));assert bank_target(g)==t
    with pytest.raises(ValueError,match='incomplete'):group_rows(task_rows([0,0])[:1])
    assert orders(task_rows([0,1]),[0.,1.])['learned']==[1,0]


def test_common_stale_cohort_exact_actor_selection():
    h=torch.zeros(1,4,26,10);h[...,9]=1;h[...,3]=1;h[...,8]=torch.arange(-25,1)*.1;h[0,2,10,9]=0;h[0,3,23,9]=0
    inp=dict(history=h,actor_mask=torch.ones(1,4,dtype=torch.bool));m=common_stale_cohort(inp);assert m.tolist()==[[False,True,False,False]]
    for delay in (2,5,10,15):
        x,_=controlled_stale(inp,delay,actor_selection=m);assert torch.equal(x['anchor_is_estimate'],m);assert x['history'][0,1,-1,9]==0 and x['history'][0,2,-1,9]==1


def test_frozen_mode_scorer_oracle_invariant():
    from audit_frozen_mode_scorer import fit_heads
    from rampd_core.learning.joint_decoder import FactualJointModel
    model=FactualJointModel(d=4,modes=3,neighbors=2);before={k:v.clone() for k,v in model.state_dict().items()};x=torch.tensor([[1.,2.,3.,4.],[2.,1.,4.,3.]]);e=torch.tensor([[4.,2.,5.],[2.,4.,5.]]);n=torch.tensor([2.,2.]);z=fit_heads(model,{'training':(x,e,n),'validation':(x,e,n)},epochs=1)
    assert len({p['validation']['oracle_ADE'] for p in z.values()})==1
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
