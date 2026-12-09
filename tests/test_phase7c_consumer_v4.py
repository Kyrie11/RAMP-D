import copy,json
import pytest,torch
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.incident_response import paired
from rampd_core.datasets.projected_pair_contract import paired_labels
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from audit_sumo_response_consumer import prepare,step_loss,evaluate,aggregate
from audit_projected_masked_consumer import verify_pair_row,prepare_arm,score_pair,forecast,COMPARISONS
from test_phase7c_qualification import pair_fixture
from test_incident_response import spec

MAP=[dict(id='lane',kind='lane',start=[0.,0.],end=[100.,0.],successors=0,predecessors=0)]

def test_response_real_gradient_and_frozen_base():
    torch.set_num_threads(1);torch.manual_seed(7);r=pair_fixture();r.update(topology_family='f',mechanism='perpendicular',split='training',digest='p');item=prepare(r,MAP);base=FactualJointModel(d=8);model=JointResponseRollout(base);initial={k:v.clone() for k,v in base.state_dict().items()};loss,j,term=step_loss(model,item,item['windows'][0],True);assert torch.isfinite(loss) and term.denominator==120
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003);loss.backward();assert model.delta.weight.grad.abs().sum()>0;opt.step();assert all(torch.equal(v,base.state_dict()[k]) for k,v in initial.items());assert model.delta.weight.abs().sum()>0
    rows=evaluate(model.eval(),[item],'joint_plus_pair');assert aggregate(rows)['joint_plus_pair:perpendicular']['effects']['6.0']['zero_MAE_m']>0
    # A future non-Ego target change must never alter either root input or query.
    q=copy.deepcopy(r);q['arms']['A']['center_xy_m'][45][1]=[1000.,1000.];z=prepare(q,MAP)
    for a,b in zip(item['pair'],z['pair']):
        assert torch.equal(a['c'],b['c']) and all(torch.equal(a['x'][k],b['x'][k]) for k in a['x'])

def test_projected_exact_mask_and_tamper():
    s=spec();s['lane']['centerline']=[[0,0],[120,0]];raw=paired(s);rows=paired_labels(raw)
    for c,r in zip(COMPARISONS,rows):verify_pair_row(raw,r,c)
    r=copy.deepcopy(rows[0]);r['paired_motion_mask'][0]=False;r['digest']=canonical_digest({k:v for k,v in r.items() if k!='digest'})
    with pytest.raises(ValueError,match='paired mask'):verify_pair_row(raw,r,COMPARISONS[0])

def test_projected_partial_consumer():
    # Test actual old projected simulator output and exact feature shape. This is
    # a synthetic declared scenario, not a WOMD/real-world performance claim.
    from rampd_core.learning.public_track_inputs import build_track_inputs
    from rampd_core.datasets.feature_contract import CATEGORIES
    s=spec();s['lane']['centerline']=[[0,0],[120,0]];raw=paired(s);label=paired_labels(raw)[0];ids=['e','f','l'];x,_=build_track_inputs([dict(time_s=0.,actors=[dict(id=v['id'],category='vehicle',state=[v['s'],0.,0.,v['v'],0.,v['length'],1.8]) for v in s['vehicles']])],'e',MAP,horizon=30,mode='ORACLE_STATE_BASELINE',cutoff_time_s=0.)
    dt=x['dt'][0];hist=x['history'][0];cv=hist[:,-1,:2,None].transpose(1,2)+hist[:,-1,4:6,None].transpose(1,2)*dt[:,None];row=dict(schema='rampd.factual_features.v2',domain='REAL_FACTUAL_LOGGED_EGO_PATH_SURROGATE',heads={'joint':True},actor_ids=ids,ego_id='e',scenario_id=s['family_id'],source_digest=s['source_digest'],split=s['split'],context={'decision_time_s':0.},frame={'origin':[20.,0.],'yaw':0.},inputs=dict(history=hist.tolist(),category=x['category'][0].tolist(),map=x['map'][0].tolist(),forecast_dt=[(i+1)/10 for i in range(30)]),candidate=dict(domain='OFFLINE_LOGGED_EGO_PATH_SURROGATE',path=[[0.,0.,(i+1)/10] for i in range(30)]),targets=dict(valid=[[False]*30]*3,xy=cv.tolist()),baseline_cv=cv.tolist())
    # Explicitly test partial data: retained arms differ in available horizon.
    label=copy.deepcopy(label);label['arms'][1][12:]=[None]*(len(label['arms'][1])-12);label['paired_motion_mask'][12:]=[False]*(len(label['paired_motion_mask'])-12);label['paired_position_delta_m'][12:]=[None]*(len(label['paired_position_delta_m'])-12)
    es=[prepare_arm(row,raw,label,j,30) for j in (0,1)];assert es[0]['H']==30 and es[1]['H']==12;model=FactualJointModel(d=8).eval();ps=[forecast(model,e,'base') for e in es];c=score_pair(es,ps,label,30);assert c['xy_knots']==84 and c['paired_knots']==24 and c['label_unknown_time_ticks']==18

def test_matched_roster_identity_and_rejection(tmp_path):
    from run_matched_managed_qualification import make_roster
    source=tmp_path/'source';fit=tmp_path/'fit';source.mkdir();fit.mkdir();(source/'rows.json').write_text('[]');(fit/'weights.pt').write_bytes(b'test');(fit/'training_report.json').write_text('{}')
    r=make_roster(source,fit,['0:slow','1:return'],45,64);assert r['methods']==['cheap','cv','base'] and not r['formal_sc'] and r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'})
    with pytest.raises(ValueError):make_roster(source,fit,['0:slow','0:slow'],45,64)
    with pytest.raises(ValueError):make_roster(source,fit,['0:slow'],-1,64)

def test_direct_response_scores_only_and_base_binding():
    from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
    torch.set_num_threads(1);r=pair_fixture();r.update(topology_family='f',mechanism='perpendicular',split='training',digest='p');e=prepare(r,MAP)['pair'][0];base=FactualJointModel(d=8).eval();model=JointResponseRollout(copy.deepcopy(base)).eval();cycle=ResourcePredictionCycle(base,direct_response=model);poly={'r':[[0,-3],[20,-3],[20,3],[0,3]]}
    a,work=cycle.score(e['x'],{'candidate':e['c']},poly,improved=False,forecast='direct_response');b,_=cycle.score(e['x'],{'candidate':e['c']},poly,improved=False)
    assert abs(a['candidate']['score']-b['candidate']['score'])<1e-6 and work['encoder_calls']==1 and len(a['candidate']['forecast_times_s'])==60
    with torch.no_grad():model.delta.bias.add_(.2)
    c,_=cycle.score(e['x'],{'candidate':e['c']},poly,improved=False,forecast='direct_response');assert c['candidate']['score']!=a['candidate']['score']
