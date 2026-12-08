import copy, hashlib, sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.task_information_bridge import resource_window_proposals
from rampd_core.learning.masked_losses import weak_motion_event_aux,public_query_relevance
from rampd_core.datasets.split_manifest import build_manifest
from rampd_core.datasets.factual_dataset import prepare
from evaluate_common_factual import common_roster
from audit_protocol_lifecycle_reuse import lifecycle,IDS


def test_window_mass_and_zero_weight_support():
    p=[dict(world_id='a',event=0,observation=0,blocked=[False,False,True]),dict(world_id='b',event=1,observation=0,blocked=[True,False,False])]
    r=resource_window_proposals([[.6,.4],[0.,0.]],p,1)
    assert r['masses']['residual']==pytest.approx(.4)
    assert r['rows'][0]['blocked_worlds']==['b']
    assert r['rows'][0]['blocked_mass_lower']==0
    assert r['first_declared_clear_check']==2
    assert not r['physical_authorization']
    with pytest.raises(ValueError):resource_window_proposals([[.6,.4],[0.,0.]],p,4)


def test_common_roster_exact_disjoint_and_train_refusal(tmp_path):
    root=tmp_path/'data';raw={}
    for split in ('training','validation'):
        d=root/split;d.mkdir(parents=True);f=d/'part.tfrecord';f.touch();raw[f]=[f'{split}{i}'.encode() for i in range(8)]
    reader=lambda p:iter(raw[p]);decoder=lambda v:SimpleNamespace(scenario_id=v.decode())
    a=build_manifest(root,train_limit=2,validation_limit=2,reader=reader,decoder=decoder)
    b=build_manifest(root,train_limit=3,validation_limit=4,reader=reader,decoder=decoder)
    out=common_roster([a,b],3,1,reader=reader,decoder=decoder)
    assert [r['scenario_id'] for r in out['records'] if r['split']=='validation']==['validation4','validation5','validation6']
    with pytest.raises(ValueError,match='evaluation-only'):prepare(out,tmp_path/'cache')
    bad=copy.deepcopy(b);bad['records'][0]['record_sha256']=hashlib.sha256(b'changed').hexdigest()
    with pytest.raises(ValueError,match='conflicting'):common_roster([a,bad],3,1,reader=reader,decoder=decoder)


def test_weak_event_aux_gradient_and_public_relevance():
    h=torch.zeros(1,4,2,10);h[...,9]=1;h[:,2,:,4]=2.;h[:,3,:,0]=20.;dt=torch.arange(1,9)[None].float()/10
    inp=dict(history=h,dt=dt,actor_mask=torch.ones(1,4,dtype=torch.bool));cand=torch.stack([dt,dt*0,dt],-1)
    target=torch.zeros(1,4,8,2);target[:,1,:,0]=dt;valid=torch.ones(1,4,8,dtype=torch.bool);valid[:,0]=False;valid[:,3,-1]=False
    xy=torch.randn(1,3,4,8,2,requires_grad=True);logits=torch.randn(1,3,requires_grad=True)
    l,n=weak_motion_event_aux(dict(xy=xy,logits=logits),inp,cand,target,valid,relevance_weight=1.)
    assert n==[1,1] and torch.isfinite(l);l.backward();assert xy.grad.abs().sum()>0 and logits.grad.abs().sum()>0
    assert xy.grad[:,:,0].abs().sum()==0 and xy.grad[:,:,3].abs().sum()==0
    r=public_query_relevance(inp,cand);assert r[0,0]==0 and r[0,1]>r[0,3] and not r.requires_grad
    assert weak_motion_event_aux(dict(xy=xy,logits=logits),inp,cand,target,valid*False)[0] is None


def test_lifecycle_command_not_authorization_or_receipt():
    def frame(t,v,d,p,o):return dict(tick=t,command=dict(version=v,direction=d),permit=p,observed={i:o for i in IDS})
    r=dict(frames=[frame(0,0,'A',None,None),frame(1,0,'A','A',None),frame(2,0,'A','A','A'),frame(3,1,'RED',None,None)])
    vs,changes=lifecycle(r);assert vs[0]['issued_tick']==0 and vs[0]['first_entry_authorized_tick']==1 and vs[0]['superseded_at_tick']==3
    assert set(vs[0]['first_positive_perception_tick'].values())=={2} and all(x['receipt_time'] is None for x in changes)
    r['frames'][0]['observed'][IDS[0]]='A'
    with pytest.raises(ValueError):lifecycle(r)


def test_factual_training_event_loss_smoke(tmp_path):
    from test_learning_pilot import proto
    from rampd_core.datasets.split_manifest import stream_records
    from rampd_core.datasets.feature_contract import build_features
    from rampd_core.learning.training import fit
    root=tmp_path/'scenario';raw={}
    for split in ('training','validation'):
        d=root/split;d.mkdir(parents=True);p=d/'part.tfrecord';p.touch();raw[p]=[split.encode()]
    def decode(b):
        p=proto(b.decode());p.timestamps_seconds.append(.8)
        for track in p.tracks:
            z=copy.copy(track.states[-1]);z.center_x+=z.velocity_x*.1;track.states.append(z)
        return p
    reader=lambda p:iter(raw[p]);m=build_manifest(root,train_limit=1,validation_limit=1,reader=reader,decoder=decode)
    from rampd_core.datasets.factual_dataset import load_cache
    prepare(m,tmp_path/'cache',horizon=6,history_steps=3,max_map=16,reader=reader,decoder=decode)
    sets,_=load_cache(tmp_path/'cache')
    _,report=fit(sets['training'],sets['validation'],epochs=1,batch_size=1,d=8,modes=3,neighbors=4,objective='radial_laplace',mode_quality_weight=.1,weak_event_weight=.1,weak_event_relevance=1.)
    a=report['history'][-1];assert a['weak_event_active_batches']==1 and sum(a['weak_event_counts'])==2 and a['weak_event_batch_mean']>0
