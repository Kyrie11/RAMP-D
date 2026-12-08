import json,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_paired_factual_arms import known_event_scores,paired_scene_bootstrap
from audit_sumo_transition_pilot import features,coverage,predict
from rampd_core.learning.task_resource_witness import resource_blocking_witness


def test_known_event_ties_and_unknown():
    z=known_event_scores([[.5,.5],[.5,.5],[1,0],[1,0]],[[False,True],[True,False],[True,True],[False,True]])
    assert z['known']==3 and z['positive']==2 and z['zero_prediction_known_positive']==1
    assert z['AP']==pytest.approx((.5+.6666666666666666)/2)
    assert paired_scene_bootstrap([2,4],[2,4],[1,1])['scene_bootstrap_95']==[0,0]


def test_resource_witness_rare_world_and_shared_blockers():
    c=np.zeros((2,3,1,2),bool);c[0,0,0,0]=True;c[0,1:,0,1]=True;d=np.ones((1,2),bool);o=np.ones((2,1,2),bool)
    z=resource_blocking_witness(c,d,o,[0,1]);assert z['possible_blocker']==[True,True,True] and z['weighted_block_probability']==[0,0,0] and z['sole_block_cells']==[1,0,0] and z['shared_block_cells']==[0,1,1]
    o[0,0,0]=False;z=resource_blocking_witness(c,d,o,[0,1]);assert not z['possible_blocker'][0]


def test_sumo_coverage_not_legal_eligibility_and_seconds():
    a=np.array([[[12.7,0],[5.5,0],[-1.7,0]],[[12.7,0],[5.54,.4],[-1.7,0]]]);r={'vehicle_length_m':4.5,'dt':.1};p={'min_gap_m':2.5}
    z=coverage([(r,p,{'A':a,'B':a})]);assert z['counts']['speed_up_crossings']==2 and z['clearance_sensitivity']['0.5']['risk_intervals']==0 and z['clearance_sensitivity']['0.0']['crossings_in_risk']==2
    assert features(a[0],4.5,2.5).shape==(2,7);assert predict('CV',a[0],4.5,2.5,None).tolist()==[0,0]

def test_matched_factual_cache_pipeline(tmp_path):
    import torch
    from test_common_factual_feature_contract import fixture_source,BASE
    from rampd_core.datasets.factual_dataset import prepare,load_cache,file_sha
    from rampd_core.datasets.split_manifest import canonical_digest
    from rampd_core.learning.training import fit
    from audit_paired_factual_arms import run
    reader,decoder,m=fixture_source(tmp_path)
    def decode(raw):
        s=decoder(raw)
        for j,state in enumerate(s.tracks[1].states):
            state.center_x=5.+max(0.,s.timestamps_seconds[j]-.2)*2.;state.velocity_x=0. if s.timestamps_seconds[j]<=.2 else 2.
        return s
    cache=tmp_path/'cache';prepare(m,cache,**BASE,reader=reader,decoder=decode,strict_geometry=True);sets,_=load_cache(cache);dirs=[]
    for name,weight in [('base',0.),('start',.1)]:
        model,report=fit(sets['training'],sets['validation'],epochs=1,d=8,modes=3,neighbors=4,partial_start_weight=weight);p=tmp_path/name;p.mkdir();torch.save(model.state_dict(),p/'weights.pt');report.update(weights_sha256=file_sha(p/'weights.pt'),checkpoint_replay_match=True,cache_summary_sha256=file_sha(cache/'summary.json'),cache_manifest_sha256=canonical_digest(m));(p/'training_report.json').write_text(json.dumps(report));dirs.append(p)
    z=run(cache,dirs,tmp_path/'compare');assert z['scenes']==1 and z['results']['base']['paired_ADE']['delta']==0 and not z['final_admission']

def test_multirate_clock_keeps_off_grid_events_and_censor():
    from rampd_core.learning.forecast_clock_contract import relative_clock
    z=relative_clock('.5','2',['.3','.4','.4','2','2.1']);assert z['grid_seconds']==['0','3/10','2/5','1/2','1','3/2','2'];assert z['events_at'][2]==[1,2] and z['after_horizon_event_indices']==[4] and not z['motion_knot'][1]
    with pytest.raises(ValueError):relative_clock('.5','2.1')
