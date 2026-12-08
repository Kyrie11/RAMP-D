"""Synthetic source/real checkpoint wiring; not a WOMD performance experiment."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_common_factual as ev
from rampd_core.datasets.factual_dataset import prepare,file_sha
from rampd_core.datasets.split_manifest import build_manifest,stream_records,canonical_digest
from rampd_core.learning.joint_decoder import FactualJointModel
from test_learning_pilot import proto

BASE=dict(horizon=6,history_steps=3,max_agents=128,max_map=16)


def test_defaults_and_explicit_map_policy():
    a=dict(BASE);b=dict(BASE,closest_map_crop=False,radius=100)
    _,p,primary,d=ev.feature_plan([a,b],'strict')
    assert primary=='shared' and not d and not p[primary]['closest_map_crop']
    b['closest_map_crop']=True
    with pytest.raises(ValueError,match='closest_map_crop'):ev.feature_plan([a,b],'strict')
    original,p,primary,d=ev.feature_plan([a,b],'shared-map-ablation')
    assert primary=='shared_closest' and d=={'closest_map_crop':[False,True]}
    assert p['shared_closest']==original[1] and p['shared_midpoint']==original[0]
    for key in ('horizon','history_steps','max_agents','max_map','radius'):
        c=dict(b,**{key:original[1][key]+1})
        with pytest.raises(ValueError,match=key):ev.feature_plan([a,c],'shared-map-ablation')
    with pytest.raises(ValueError,match='unknown'):ev.normalize_settings(dict(a,unknown=True))
    with pytest.raises(ValueError,match='missing'):ev.normalize_settings({'horizon':6})
    with pytest.raises(ValueError,match='invalid'):ev.normalize_settings(dict(a,closest_map_crop='False'))


def fixture_source(tmp_path):
    root=tmp_path/'data';raw={}
    for split in ('training','validation'):
        d=root/split;d.mkdir(parents=True);f=d/'part.tfrecord';f.touch();raw[f]=[f'{split}{i}'.encode() for i in range(5)]
    def decode(b):
        p=proto(b.decode());p.timestamps_seconds.append(.8)
        for track in p.tracks:
            z=copy.copy(track.states[-1]);z.center_x+=z.velocity_x*.1;track.states.append(z)
        # Segment with midpoint outside radius but closest point inside radius.
        lane=copy.copy(p.map_features[0]);lane.id=11;lane.lane=copy.copy(lane.lane);lane.lane.polyline=[Obj(x=90.,y=0.,z=0.),Obj(x=160.,y=0.,z=0.)];p.map_features.append(lane)
        return p
    reader=lambda p:iter(raw[p]);m=build_manifest(root,train_limit=1,validation_limit=1,reader=reader,decoder=decode)
    return reader,decode,m


def test_real_checkpoints_paired_run_and_binding(tmp_path,monkeypatch):
    reader,decode,m=fixture_source(tmp_path)
    caches=[];runs=[]
    for j,crop in enumerate((False,True)):
        c=tmp_path/f'cache{j}';r=tmp_path/f'run{j}';r.mkdir();caches.append(c);runs.append(r)
        prepare(m,c,**BASE,closest_map_crop=crop,reader=reader,decoder=decode,strict_geometry=True)
        torch.manual_seed(j);model=FactualJointModel(8,3,4);torch.save(model.state_dict(),r/'weights.pt')
        rr=dict(settings=dict(d=8,modes=3,neighbors=4),weights_sha256=file_sha(r/'weights.pt'),active_heads=['joint'],checkpoint_replay_match=True,cache_manifest_sha256=canonical_digest(m),cache_summary_sha256=file_sha(c/'summary.json'))
        (r/'training_report.json').write_text(json.dumps(rr))
    # Only raw reader/protobuf are synthetic; use real manifest/cache/hash/model loading.
    original_roster=ev.common_roster
    monkeypatch.setattr(ev,'common_roster',lambda *a:original_roster(*a,reader=reader,decoder=decode))
    monkeypatch.setattr(ev,'stream_records',lambda *a,**k:stream_records(*a,**k,reader=reader,decoder=decode))
    with pytest.raises(ValueError,match='closest_map_crop'):ev.run(caches,runs,[],tmp_path/'strict',2,1)
    assert not (tmp_path/'strict').exists()
    out=tmp_path/'paired';report=ev.run(caches,runs,[],out,2,1,'shared-map-ablation')
    assert report['accepted']==2 and report['requested']==2 and not report['rejected']
    assert report['results']==report['results_by_policy']['shared_closest']
    assert report['native_contract_results'][0]['top1_ADE_m']==report['results_by_policy']['shared_midpoint'][0]['top1_ADE_m']
    assert report['native_contract_results'][1]['top1_ADE_m']==report['results_by_policy']['shared_closest'][1]['top1_ADE_m']
    assert len({(r['valid_knots'],r['valid_actors'],r['cv_ADE_m']) for p in report['results_by_policy'].values() for r in p})==1
    assert report['optimization_steps']==0 and not report['training_allowed'] and not report['physical_authorization']
    rows=[json.loads(line) for line in (out/'per_scene.jsonl').read_text().splitlines()]
    assert [r['scenario_id'] for r in rows]==['validation1','validation2']
    assert all(set(r['models_by_policy'])=={'shared_closest','shared_midpoint'} for r in rows)
    # Confirm two crop settings actually differ in the synthetic map.
    record=next(stream_records(m,reader=reader,decoder=decode))
    _,policies,_,_=ev.feature_plan([BASE,dict(BASE,closest_map_crop=True)],'shared-map-ablation')
    batches,error=ev.matched_batches(record,policies);assert not error
    assert batches['shared_closest']['inputs']['map'].shape[-2]>batches['shared_midpoint']['inputs']['map'].shape[-2]
    # Refuse a changed cache even if model hash itself is valid.
    with pytest.raises(ValueError,match='training cache binding'):ev.run(caches,list(reversed(runs)),[],tmp_path/'wrong',2,1,'shared-map-ablation')


def test_pair_admission_and_nonmap_mismatch(tmp_path,monkeypatch):
    reader,decode,m=fixture_source(tmp_path);record=next(stream_records(m,reader=reader,decoder=decode));_,policies,_,_=ev.feature_plan([BASE,dict(BASE,closest_map_crop=True)],'shared-map-ablation')
    original=ev.build_features
    def reject(r,**s):
        if not s['closest_map_crop']:raise ValueError('no local static map geometry')
        return original(r,**s)
    monkeypatch.setattr(ev,'build_features',reject)
    batches,error=ev.matched_batches(record,policies);assert batches is None and error['policy']=='shared_midpoint'
    def alter(r,**s):
        row=original(r,**s)
        if not s['closest_map_crop']:row['targets']['xy'][1][0][0]+=1
        return row
    monkeypatch.setattr(ev,'build_features',alter)
    with pytest.raises(ValueError,match='non-map'):ev.matched_batches(record,policies)
