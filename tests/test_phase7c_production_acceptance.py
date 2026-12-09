import copy,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.stale_evaluation_manifest import validation_partition,fresh_manifest
from rampd_core.datasets.split_manifest import canonical_digest,build_manifest
from rampd_core.datasets.factual_dataset import prepare,file_sha
from rampd_core.learning.joint_decoder import FactualJointModel
from export_finite_task_views import family_rows
from export_sumo_crossing_views import footprint,replay,run as crossing_export
from audit_scoped_release import factual_stats,sumo_stats,task_stats,declared_stats


def test_stale_fresh_exclusion_and_guard(tmp_path):
    from test_common_factual_feature_contract import fixture_source
    reader,decode,base=fixture_source(tmp_path);proposed=build_manifest(base['root'],train_limit=1,validation_limit=3,reader=reader,decoder=decode,max_shards=1)
    fresh,overlap=validation_partition(base,proposed);assert len(fresh)==2 and len(overlap)==1 and set(overlap[0]['matched_by'])=={'scenario_id','record_sha256','source_location'}
    new=fresh_manifest(base,validation_limit=2,max_shards=1,exclude_manifests=[proposed],reader=reader,decoder=decode)
    assert new['evaluation_only'] and len(validation_partition(base,new)[0])==2 and not validation_partition(proposed,new)[1]
    assert len(new['excluded_validation_records'])==3
    with pytest.raises(ValueError,match='evaluation-only'):prepare(new,tmp_path/'forbidden')


def test_stale_cli_run_fresh_subset_and_cohort(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    from audit_stale_fixed_cohort import run
    reader,decode,base=fixture_source(tmp_path)
    def long(raw):
        p=decode(raw);p.timestamps_seconds=[j*.1 for j in range(61)]
        for j,tr in enumerate(p.tracks):
            start=copy.copy(tr.states[0]);tr.states=[]
            for t in p.timestamps_seconds:
                a=copy.copy(start);a.center_x+=t*(j+1);a.velocity_x=j+1;tr.states.append(a)
        return p
    cache=tmp_path/'cache';prepare(base,cache,**BASE,reader=reader,decoder=long,strict_geometry=True)
    fit=tmp_path/'fit';fit.mkdir();torch.save(FactualJointModel(8,3,4).state_dict(),fit/'weights.pt');(fit/'training_report.json').write_text(json.dumps(dict(settings=dict(d=8,modes=3,neighbors=4),weights_sha256=file_sha(fit/'weights.pt'),active_heads=['joint'],checkpoint_replay_match=True,cache_manifest_sha256=canonical_digest(base),cache_summary_sha256=file_sha(cache/'summary.json'))))
    proposed=build_manifest(base['root'],train_limit=1,validation_limit=3,max_shards=1,reader=reader,decoder=long);m=tmp_path/'m.json';m.write_text(json.dumps(proposed));torch.set_num_threads(1)
    with pytest.raises(ValueError,match='1 overlapping'):run(m,cache,fit,tmp_path/'bad',2,7,reader=reader,decoder=long)
    with pytest.raises(ValueError,match='insufficient fresh'):run(m,cache,fit,tmp_path/'bad',3,7,'exclude',reader=reader,decoder=long)
    z=run(m,cache,fit,tmp_path/'good',2,7,'exclude',reader=reader,decoder=long);assert len(z['excluded_overlaps'])==1 and z['cohort_scenes']==2 and len({v['knots'] for v in z['results'].values()})==1 and z['optimization_steps']==0


def test_independent_finite_task_nonnegative_scope():
    f,rs=family_rows(34000,'training');assert rs and all(r['targets']['general_deferral'] is None and r['targets']['physical_margin'] is None for r in rs)
    for r in rs:
        t=r['targets'];assert (t['remaining_forced_wait_s'] is not None)==bool(t['viability'])


def test_factual_semantic_audit(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    from export_frozen_factual_views import run
    reader,decode,m=fixture_source(tmp_path);cache=tmp_path/'cache';prepare(m,cache,**BASE,reader=reader,decoder=decode,strict_geometry=True);out=tmp_path/'views';run(cache,out,reader=reader,decoder=decode);r=factual_stats(out);assert r['training:scenes']==1 and r['validation:scenes']==1


def state(x,y,angle):return dict(front_xy=[x,y],angle_deg=angle,speed_mps=0.,length_m=4.,width_m=2.,road_id='road',lane_id='lane')
def test_sumo_crossing_footprint_and_replay(tmp_path):
    c,p=footprint(state(10,20,90));assert np.allclose(c,[8,20]) and np.allclose(p.bounds,[6,19,10,21]);c,p=footprint(state(10,20,0));assert np.allclose(c,[10,18]) and np.allclose(p.bounds,[9,16,11,20])
    def fixture(d,seed):
        d.mkdir();(d/'net.xml').write_text('<net><junction id="j" shape="-2,-2 2,-2 2,2 -2,2"/></net>');
        for n in ('nodes.xml','edges.xml','connections.xml'):(d/n).write_text('<fixture/>')
        (d/'routes.xml').write_text(f'<routes><route id="ew" edges="west_in east_out"/><route id="sn" edges="south_in north_out"/><vehicle id="follow" departPos="{seed}"/></routes>')
        for arm,release in [('A',1),('AA',1),('B',2)]:
            frames=[]
            for k in range(4):
                frames.append(dict(tick=k,time_s=.1+k*.1,state={'ego':state(-5+(k if k>release else 0),0,90),'cross':state(0,-10+(k if k>release else 0),0),'follow':state(0,-20-seed,0)},ego_command_previous_interval=None if k==0 else 0. if k-1<release else -1.,colliding=[],teleported=0))
            (d/(arm+'.json')).write_text(json.dumps(frames))
        s=dict(scope='SUMO_PERPENDICULAR_CROSSING_RAW_REVIEW',seed=seed,steps=3,dt_s=.1,release_ticks=[1,2],hashes={p.name:file_sha(p) for p in d.iterdir()},training_allowed=False,online_allowed=False,formal_sc=False);(d/'summary.json').write_text(json.dumps(s));return d
    a=fixture(tmp_path/'a',1);b=fixture(tmp_path/'b',2);r=replay(a);assert r['paired_non_ego_position_delta_m'][2][0][1]!=0
    out=tmp_path/'labels';s=crossing_export([a],[b],out);assert s['pairs']==2 and s['counts']['validation:effect_pairs']==1
    from audit_portable_scoped import crossing_stats
    v2=tmp_path/'v2';crossing_export([a],[b],v2,retain_footprints=True);assert crossing_stats(v2)['counts']['training:bound_geometry_arms']==2
    with pytest.raises(ValueError,match='family split'):crossing_export([a],[a],tmp_path/'bad')
    (a/'B.json').write_text('[]')
    with pytest.raises(ValueError,match='source binding'):replay(a)
