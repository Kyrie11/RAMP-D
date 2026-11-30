import pytest, torch, math
from rampd_core.datasets.derived_supervision import crossing_support,raw_geometry_labels
from rampd_core.learning.start_residual import start_time_support,start_support_nll
from rampd_core.learning.marked_transition import protocol_marked_log_probs,marginal_time
from rampd_core.learning.behavior_likelihood import SoftWorldBelief
from rampd_core.datasets.joint_response_reference import rollout,supervision,geometry,IDS

def test_crossing_censor_and_unknown():
    p=[[.1,0],[.2,0],[1.,0]]
    assert crossing_support([0,0],p,[True,False,True])['allowed']==[True,False,True,True]
    assert crossing_support([0,0],p,[True,True,True])['allowed']==[False,False,False,True]
    assert not crossing_support([0,0],p,[False,True,True])['known']
    cur=torch.zeros(1,1,2);target=torch.tensor(p)[None,None];valid=torch.tensor([[[True,False,True]]]);a,m=start_time_support(cur,target,valid,torch.ones(1,1,dtype=torch.bool));assert a[0,0].tolist()==[True,False,True,True]
    logits=torch.zeros(1,1,4,requires_grad=True);loss=start_support_nll(logits.log_softmax(-1),a,m);assert loss.item()==pytest.approx(-math.log(.75));loss.backward();assert torch.isfinite(logits.grad).all()
    assert start_support_nll(logits.log_softmax(-1),torch.ones_like(a),m) is None

def test_probability_extreme_keeps_support_unknown():
    b=SoftWorldBelief(2);c=torch.ones(2,dtype=torch.bool);assert b.update(0,c,torch.tensor([-1e308,1e308],dtype=torch.float64)) is None;assert b.support.tolist()==[True,True];assert b.update(1,torch.tensor([True,False]),torch.zeros(2)) is None;assert b.support.tolist()==[True,False]

def test_impossible_mark_marginal_backward():
    h=torch.zeros(1,3,requires_grad=True);z=torch.zeros(1,3,3,requires_grad=True);a=torch.ones(1,3,3,dtype=torch.bool);a[:,0]=False
    p=marginal_time(protocol_marked_log_probs(h,z,a),3);assert p[0,1].isneginf();(-p[0,2]).backward();assert torch.isfinite(h.grad).all() and torch.isfinite(z.grad).all()

def test_world_rollout_prefix_and_supervision():
    c=dict(family=0,wait=0,ack=1,release=(0,2,0,1),reaction=(0,1,2,3),steps=30)
    r=rollout(**c);rows=list(supervision(r,'training'));assert len(rows)==29 and all(x['model_training_allowed'] and not x['formal_sc'] for x in rows)
    s=rollout(**dict(c,steps=40));assert r['frames']==s['frames'][:30]
    p=rollout(**c,policy=lambda x:[True]*4);assert p['generated_by']=='PREDICTED_RESPONSE'
    with pytest.raises(ValueError):list(supervision(p,'training'))
    assert all(r['frames'][0]['actions'][i]==rollout(**dict(c,wait=8))['frames'][0]['actions'][i] for i in IDS[1:])
    for f in r['frames']:
        assert all(f['next_state'][i]-f['state'][i]==f['actions'][i] for i in IDS)

def test_raw_geometry_labels_unknown_not_empty_and_signal_censor():
    # Independent fixture, no historical inventory or actual Waymo runtime.
    from rampd_core.datasets.public_map_context import temporal_lane_hypotheses
    def s(x,t,valid=True):return dict(x=x,y=0.,heading=0.,length=2.,width=1.,valid=valid,observed=valid,timestamp=t,vx=0.,vy=0.)
    def pt(x,y=0):return dict(x=x,y=y)
    lane=dict(kind='lane',feature_id='L',vertices=[pt(-10),pt(10)],successors=[],predecessors=[],attributes={})
    cross=dict(kind='crosswalk',feature_id='R',vertices=[pt(0,-2),pt(2,-2),pt(2,2),pt(0,2)],attributes={})
    signal=dict(timestep=1,timestamp_s=1.,lane_id='L',state='STOP')
    r=dict(scene=dict(manifest=dict(scenario_id='S',coordinate_frame='world',source_digest='d',split='validation',current_time_index=1,timestamps=[0.,1.,2.,3.]),tracks=[dict(track_id='E',is_sdc=True,category='vehicle',states=[s(-4,0),s(-2,1),s(0,2),s(2,3)]),dict(track_id='A',is_sdc=False,category='vehicle',states=[s(-5,0),s(-5,1),s(-5,2,False),s(1,3)])],map_context=dict(scenario_id='S',coordinate_frame='world',source_map_sha256='m',primitives=[lane,cross],signals=[signal,dict(signal,timestep=3,timestamp_s=3.,state='GO')])) )
    m=temporal_lane_hypotheses(r);assert m['actors'][0]['lane_hypotheses'][0]['lane_id']=='L';assert m['actors'][0]['lane_hypotheses'][0]['public_signal'] is None
    q=raw_geometry_labels(r,horizon=2);assert q['resource_id']=='R' and q['occupancy'][0]['sampled_contact']==[False,True,True] and q['occupancy'][1]['sampled_contact']==[False,None,True];assert q['signal_transitions'][0]['first_sampled_change'] is None and q['signal_transitions'][0]['ego_observed'] is None
    r['scene']['tracks'][0]['states'][3]['x']=1000;assert temporal_lane_hypotheses(r)==m
