import copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
from rampd_core.datasets.split_manifest import SCHEMA,canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from audit_sumo_response_consumer import prepare,mechanism_of,audit_inputs
from audit_projected_masked_consumer import verify_pair_row
from export_sumo_crossing_views import run as export
from derive_womd_physical_v5 import scan_new,freeze_partitions,validate_extension
from test_phase7c_qualification import pair_fixture
from test_incident_response import spec
from rampd_core.datasets.incident_response import paired
from rampd_core.datasets.projected_pair_contract import paired_labels

MAP=[dict(id='lane',kind='lane',start=[0.,0.],end=[100.,0.],successors=0,predecessors=0)]

def test_legacy_omitted_mechanism_and_source_unchanged():
    torch.set_num_threads(1);r=pair_fixture();r.update(topology_family='f',split='training',digest='p');before=copy.deepcopy(r)
    item=prepare(r,MAP);assert item['mechanism']=='perpendicular' and r==before and 'mechanism' not in r
    for value in ('turn','merge'):
        assert mechanism_of(dict(r,mechanism=value))==value
    with pytest.raises(ValueError,match='unknown SUMO mechanism'):mechanism_of(dict(r,mechanism='unknown'))


def make_capture(d,seed,variant,angle=90):
    # A serialized test capture exercising the REAL exporter, not a SUMO run.
    d.mkdir();from math import cos,sin,radians
    x,y=100*cos(radians(angle)),100*sin(radians(angle));(d/'nodes.xml').write_text(f'<nodes><node id="j" x="0" y="0"/><node id="north" x="{x}" y="{y}"/></nodes>')
    (d/'net.xml').write_text('<net><junction id="j" shape="-2,-2 2,-2 2,2 -2,2"/><edge id="west_in"><lane id="west_in_0" length="100" shape="-100,0 0,0"/></edge><edge id="south_in"><lane id="south_in_0" length="100" shape="0,-100 0,0"/></edge></net>')
    for n in ('edges.xml','connections.xml'):(d/n).write_text('<fixture/>')
    ego_out,cross_out=('east_out','north_out') if variant=='perpendicular' else ('north_out','east_out')
    (d/'routes.xml').write_text(f'<routes><vType id="car" maxSpeed="5"/><route id="ew" edges="west_in {ego_out}"/><route id="sn" edges="south_in {cross_out}"/><vehicle id="cross" departPos="70" type="car"/><vehicle id="follow" departPos="55" type="car"/></routes>')
    def state(x,y,angle):return dict(front_xy=[x,y],angle_deg=angle,speed_mps=1.,length_m=4.,width_m=2.,road_id='road',lane_id='lane')
    for a,release in [('A',0),('AA',0),('B',10)]:
        rows=[]
        for k in range(61):
            rows.append(dict(tick=k,time_s=.1*k,state={'ego':state(-50+k*.1,0,90),'cross':state(0,-40+k*.1+(1 if a=='B' and k>=45 else 0),0),'follow':state(0,-60+k*.1,0)},ego_command_previous_interval=None if k==0 else 0. if k-1<release else -1.,colliding=[],teleported=0))
        (d/(a+'.json')).write_text(json.dumps(rows))
    s=dict(scope='SUMO_PERPENDICULAR_CROSSING_RAW_REVIEW' if variant=='perpendicular' else 'SUMO_JUNCTION_VARIANT_RAW_REVIEW',seed=seed,steps=60,dt_s=.1,release_ticks=[0,10],hashes={p.name:file_sha(p) for p in d.iterdir()},training_allowed=False,online_allowed=False,formal_sc=False,coverage_configuration=dict(angle_deg=angle,cross_distance_m=30,follow_spacing_m=15,cross_max_speed_mps=5))
    if variant!='perpendicular':s['mechanism']=variant
    (d/'summary.json').write_text(json.dumps(s));return d


def test_actual_exporter_to_model_independent_consumer(tmp_path):
    a=make_capture(tmp_path/'a',7,'perpendicular');b=make_capture(tmp_path/'b',17,'turn');out=tmp_path/'views';export([a],[b],out,retain_footprints=True);rows=list(map(json.loads,(out/'pairs.jsonl').open()));assert 'mechanism' not in rows[0] and rows[1]['mechanism']=='turn';h=file_sha(out/'pairs.jsonl')
    r=audit_inputs(out,tmp_path/'audit');assert r['pairs']==2 and r['by_split_mechanism']=={'training:perpendicular':1,'validation:turn':1} and r['root_paired_actor_knots']==240 and file_sha(out/'pairs.jsonl')==h and r['training_allowed'] is False


def test_projected_clock_and_pair_support():
    s=spec();s['lane']['centerline']=[[0,0],[120,0]];raw=paired(s);label=paired_labels(raw)[0];verify_pair_row(raw,label,('A','B','EGO_CONTROL_ONLY'))
    from rampd_core.learning.event_loss import event_clock_nll
    from rampd_core.datasets.rule_overlay import clock_bin_target
    edges=[str(i) for i in range(4)];q=[clock_bin_target(edges,kind='EXACT',value='1'),clock_bin_target(edges,kind='RIGHT_CENSORED',value='2'),clock_bin_target(edges,kind='UNKNOWN')];x=torch.zeros(3,4,requires_grad=True);loss=event_clock_nll(x,torch.tensor([t['allowed'] for t in q]),torch.tensor([t['known'] for t in q]));loss.backward();assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad[2])==0 and torch.count_nonzero(x.grad[0])>0


def test_full_local_extension_excludes_previous_and_partition_disjoint(tmp_path):
    root=tmp_path;files={}
    for sp in ('training','validation'):
        (root/sp).mkdir()
        for j in (0,1):
            p=root/sp/f'{j}.tfrecord';p.touch();files[p]=[f'{sp}-{j}-{k}'.encode() for k in (0,1)]
    def row(sp,j,k):
        raw=files[root/sp/f'{j}.tfrecord'][k];return dict(split=sp,scenario_id=raw.decode(),shard=f'{sp}/{j}.tfrecord',record_index=k,record_sha256=hashlib.sha256(raw).hexdigest())
    base=dict(schema=SCHEMA,scope='BOUNDED_OFFICIAL_DIRECTORY_PILOT',root=str(root),records=[row('training',0,0),row('validation',0,0)],excluded_validation_records=[row('validation',1,0)],excluded=[],overlap_guarantee='EXACT_ID_AND_RECORD_ONLY_WITHIN_PILOT')
    rr,sh,counts=scan_new(base,reader=lambda p:iter(files[p]),decoder=lambda raw:SimpleNamespace(scenario_id=raw.decode()));assert len(rr)==5 and counts=={'training':4,'validation':4}
    ms=freeze_partitions(base,rr,2);assert set(r['scenario_id'] for r in ms[0]['records']).isdisjoint(r['scenario_id'] for r in ms[1]['records']) and sum(len(m['records']) for m in ms)==5
    bad=copy.deepcopy(ms[0]);bad['records'].append(base['records'][0])
    with pytest.raises(ValueError):validate_extension(base,bad)
    files[root/'training'/'0.tfrecord'][0]=b'changed'
    with pytest.raises(ValueError,match='old record'):scan_new(base,reader=lambda p:iter(files[p]),decoder=lambda raw:SimpleNamespace(scenario_id=raw.decode()))


def test_legacy_exporter_through_checkpoint_training(tmp_path):
    from audit_sumo_response_consumer import run,load_diagnostic_response
    from rampd_core.learning.joint_decoder import FactualJointModel
    a=make_capture(tmp_path/'a',7,'perpendicular');b=make_capture(tmp_path/'b',17,'turn');views=tmp_path/'views';export([a],[b],views,retain_footprints=True)
    fit=tmp_path/'fit';fit.mkdir();settings=dict(d=8,modes=3,neighbors=4);torch.manual_seed(7);model=FactualJointModel(**settings);torch.save(model.state_dict(),fit/'weights.pt')
    (fit/'training_report.json').write_text(json.dumps(dict(settings=settings,weights_sha256=file_sha(fit/'weights.pt'),active_heads=['joint'],checkpoint_replay_match=True,cache_manifest_sha256='fixture')))
    out=tmp_path/'fit_response';r=run(views,fit,out,epochs=1,seed=7)
    assert set(r['checkpoints'])=={'joint_only','joint_plus_pair'} and r['train_pairs']==1 and r['validation_pairs']==1 and r['training_allowed'] is False
    for variant,h in r['checkpoints'].items():
        assert file_sha(out/(variant+'.pt'))==h
        load_diagnostic_response(out,fit,variant)
