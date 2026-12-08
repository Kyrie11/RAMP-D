import sys,json
from pathlib import Path
import numpy as np
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.public_world_filter import PublicWorldFilter,emission_loglik
from rampd_core.learning.factual_event_views import start_support,start_mode_mass,partial_start_aux,speed_views
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.datasets.response_episode_views import risk_windows
from rampd_core.finite_commitment_reference import BranchWorld
from rampd_core.learning.finite_decision_teacher import decision_teacher
from audit_response_distribution import fair_binary,joint_energy
from probe_sumo_queue_intervention import command_at


def test_public_filter_keeps_support_and_distinguishes_missing():
    f=PublicWorldFilter(('rare','likely'),[.001,.999]);p=[[0,0],[1,1]];obs=[0,np.nan];m=np.array([True,False]);
    ll=emission_loglik(p,[None,'A'],obs,m,None,False,sigma=.5,receipt_error=.02)
    z=emission_loglik(p,[None,'A'],obs,m,None,True,sigma=.5,receipt_error=.02)
    assert z[0]-z[1]>ll[0]-ll[1]
    prior=f.weights.copy();f.update(0,[0.,0.]);assert np.allclose(prior,f.weights)
    f.update(1,[-1000,0]);assert f.ids==('rare','likely') and f.receipt()['hard_support_unchanged'];assert f.weights[0]==0.
    with pytest.raises(ValueError,match='OUTSIDE'):f.update(2,[-np.inf,-np.inf])
    assert f.tick==1
    f.update(2,[0,-1000]);assert np.allclose(f.weights,prior) # log-domain recovery after float underflow
    with pytest.raises(ValueError):f.update(4,ll)


def fixture():
    h=torch.zeros(1,3,2,10);h[...,9]=1;c=torch.zeros(1,3,5);c[:,:,0]=1
    i=dict(history=h,category=c,actor_mask=torch.ones(1,3,dtype=torch.bool),dt=torch.arange(1,7)[None]*.1)
    y=torch.zeros(1,3,6,2);y[0,1,2:,0]=.6;y[0,2,:,0]=.1
    v=torch.ones(1,3,6,dtype=torch.bool);v[:,0]=False;v[0,1,1]=False;v[0,2,2]=False
    y[~v]=float('nan');return i,y,v


def test_sampled_start_support_and_gradient():
    i,y,v=fixture();a,c=start_support(i,y,v)
    assert a[0,1].tolist()==first_sample_support([False,None,True,True,True,True])['allowed']
    assert a[0,2].tolist()==first_sample_support([False,False,None,False,False,False])['allowed']
    xy=torch.zeros(1,2,3,6,2);xy[0,1,1,:,0]=torch.arange(1,7)*.2;xy.requires_grad_();logits=torch.zeros(1,2,requires_grad=True);pred=dict(xy=xy,logits=logits)
    hard=start_mode_mass(pred,i);soft=start_mode_mass(pred,i,soft=True);assert torch.allclose(hard.sum(-1),torch.ones(1,3));assert torch.allclose(soft.sum(-1),torch.ones(1,3));assert (soft>=0).all()
    # A stationary path does not accumulate independent sigmoid hazards.
    assert float(soft[0,2,1:].sum().detach())<.05
    loss,n=partial_start_aux(pred,i,y,v);assert n==2;loss.backward();assert torch.isfinite(xy.grad).all() and logits.grad.abs().sum()>0
    i['category'][0,1]=torch.tensor([0,1,0,0,0]);_,c=start_support(i,y,v);assert not c[0,1]
    v[:]=False;loss,n=partial_start_aux(pred,i,y,v);assert loss is None and n==0


def test_chord_vs_polyline_turn_and_mask():
    i,y,v=fixture();i['history'][0,1,-1,4]=2.;y[0,1]=torch.tensor([[0.,0.],[.2,0.],[.2,.2],[0.,.2],[-.2,.2],[0.,0.]]);v[0,1]=True
    s=speed_views(i,y,v,i['dt']);assert s['chord_drop'][0,1] and not s['polyline_drop'][0,1] and s['mask'][0,1]
    v[0,1,2]=False;assert not speed_views(i,y,v,i['dt'])['mask'][0,1]


def test_episode_unknown_interruption_and_long_wait():
    e=risk_windows(list(range(9)),[True,True,False,True,True,None,True,True],[False,False,None,False,None,None,False,True],previous_condition=False)
    assert [r['termination'] for r in e]==['ELIGIBILITY_INTERRUPTED','MOTION_UNKNOWN','MOVE_OBSERVED'];assert e[-1]['onset_known'] is False and e[-1]['first_event_end_tick']==8
    z=risk_windows(list(range(21)),[True]*20,[False]*20,previous_condition=False);assert z[0]['termination']=='HORIZON_END' and len(z[0]['outcomes'])==20


def test_fair_ensemble_and_joint_dependence():
    p,f=fair_binary([[0,1],[1,0]],[1,1]);assert np.allclose(p,.25) and np.allclose(f,0)
    # Same component marginals, different dependence -> joint energy differs.
    a=[[0,0],[1,1]];b=[[0,1],[1,0]];assert joint_energy(a,[0,0])!=joint_energy(b,[0,0]);assert joint_energy([[0,0]],[0,0])==0


def test_finite_deadline_does_not_substitute_latest_start():
    a=decision_teacher([BranchWorld('a','A',8,3,6),BranchWorld('b','B',9,3,7)],common_travel=10)
    assert a['known_branch_latest_start_ticks']==5 and a['restricted_dynamic_deferral_ticks'] is None and a['full_finite_viable'] and a['general_deferral'] is None
    b=decision_teacher([BranchWorld('a','A',8,3,3),BranchWorld('b','B',9,3,4)])
    assert b['restricted_dynamic_deferral_ticks']==5 and b['separation_ticks']==3 and b['restricted_ICG_positive'] is False
    c=decision_teacher([BranchWorld('a','A',8,3,None),BranchWorld('b','B',9,3,None)])
    assert c['separation_unbounded'] and c['restricted_dynamic_deferral_ticks'] is None


def test_sumo_shared_pulse_clock():
    a=[command_at(k,2,(6,8)) for k in range(10)];b=[command_at(k,4,(6,8)) for k in range(10)]
    assert a[:2]==b[:2] and a[2:4]!=b[2:4] and a[4:]==b[4:] and a[6:8]==[0.,0.]


def test_actual_factual_training_and_cache_audit_fixture(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    from rampd_core.datasets.factual_dataset import prepare,load_cache,file_sha
    from rampd_core.learning.training import fit
    from rampd_core.datasets.split_manifest import canonical_digest
    from audit_factual_task_signals import run
    reader,decoder,m=fixture_source(tmp_path)
    def decode(raw):
        scene=decoder(raw)
        for j,state in enumerate(scene.tracks[1].states):
            t=scene.timestamps_seconds[j];state.center_x=5.+max(0.,t-.2)*2.;state.velocity_x=0. if t<=.2 else 2.
        return scene
    p=tmp_path/'cache';prepare(m,p,**BASE,reader=reader,decoder=decode,strict_geometry=True)
    sets,s=load_cache(p);model,report=fit(sets['training'],sets['validation'],epochs=1,d=8,modes=3,neighbors=4,partial_start_weight=.1)
    assert report['history'][1]['partial_start_targets']>0
    q=tmp_path/'fit';q.mkdir();torch.save(model.state_dict(),q/'weights.pt');report.update(weights_sha256=file_sha(q/'weights.pt'),checkpoint_replay_match=True,cache_summary_sha256=file_sha(p/'summary.json'),cache_manifest_sha256=canonical_digest(m));(q/'training_report.json').write_text(json.dumps(report))
    z=run(p,q,tmp_path/'audit');assert not z['training_allowed'] and z['mode_gap']['all']['knots']>0
    from audit_factual_raw_event_parity import run as raw_replay
    a=raw_replay(p,tmp_path/'raw',1,reader=reader,decoder=decode);assert a['scenes']==2 and a['counts']['start_support_exact_match']==2 and a['start_threshold_or_support_mismatches']==0
    with pytest.raises(ValueError,match='double count'):fit(sets['training'],sets['validation'],epochs=1,partial_start_weight=.1,weak_event_weight=.1)


def test_sumo_pulse_audit_fixture_and_tamper(tmp_path):
    from audit_sumo_pair_evidence import audit
    from audit_response_mechanism_coverage import sumo_rows
    from rampd_core.datasets.factual_dataset import file_sha
    p=tmp_path; (p/'routes.xml').write_text('<routes><vType length="4.5" minGap="2.5"/></routes>');(p/'net.xml').write_text('<net/>')
    for arm,d in [('A',2),('AA',2),('B',4)]:
        trace=[];position=60.
        for k in range(11):
            cmd=None if not k else command_at(k-1,d,(6,8));velocity=0. if cmd in (None,0.) else 1.;position+=velocity*.1
            trace.append(dict(tick=k,time_s=.1*k,state={'ego':[position,velocity],'B':[50.,0.],'C':[40.,0.]},ego_command=cmd,colliding=[]))
        (p/(arm+'.json')).write_text(json.dumps(trace))
    names=('routes.xml','net.xml','A.json','AA.json','B.json');s=dict(scope='SUMO_SAMPLED_EGO_RELEASE_INTERVENTION_NOT_REAL_DRIVER_OR_OBSERVATION',hashes={k:file_sha(p/k) for k in names},step_s=.1,intervention=dict(A_release_tick=2,B_release_tick=4),shared_hold_ticks=[6,8],seed=1)
    (p/'summary.json').write_text(json.dumps(s));r,l=audit(p);assert l['shared_hold_ticks']==[6,8] and len(list(sumo_rows(p,(80.,90.),.5)))==4
    s['shared_hold_ticks']=[7,8];(p/'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError,match='trace contract'):audit(p)
