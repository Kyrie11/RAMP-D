import copy, numpy as np, pytest, torch
from audit_sumo_joint_signal import horizon_stats,predict,free_mean,frames
from rampd_core.learning.joint_decoder import FactualJointModel
from audit_preparation_task_signal import features,source_of
from run_task_policy_pilot import make_game
from audit_native_transfer_signal import check_row
from rampd_core.datasets.split_manifest import canonical_digest

def pair_fixture():
    n=61;ids=['ego','cross','follow'];a=np.zeros((n,3,2));a[:,0,0]=np.arange(n)*.1;a[:,1,0]=10;a[:,1,1]=np.arange(n)*.1;a[:,2,0]=15;b=a.copy();b[45:,1,1]+=1
    def arm(v):
        return dict(center_xy_m=v.tolist(),actual_times_s=(np.arange(n)*.1).tolist(),footprint_inputs=[[dict(angle_deg=90.,speed_mps=1.,length_m=4.5,width_m=1.8) for _ in ids] for _ in v])
    return dict(actor_ids=ids,arms={'A':arm(a),'B':arm(b)},paired_non_ego_position_delta_m=(b[:,1:]-a[:,1:]).tolist(),intervention_release_ticks=[0,10],dt_s=.1)

def test_horizon_and_wrong_delta():
    r=pair_fixture();z=horizon_stats(r);assert z['horizons']['3']['nonzero'] is False and z['horizons']['6']['nonzero'] is True and z['first_effect_s']==4.5
    r['paired_non_ego_position_delta_m'][1][0][0]=1
    with pytest.raises(ValueError):horizon_stats(r)

def test_free_rollout_is_query_only():
    torch.set_num_threads(1);torch.manual_seed(7);m=FactualJointModel(d=16).eval();r=pair_fixture();f=frames(r,'A');maps=[dict(id='lane',kind='lane',start=[0.,0.],end=[100.,0.],successors=0,predecessors=0)];q=[[float(k)/10,0.,k/10] for k in range(1,61)];z=free_mean(m,f[:1],q,maps,r['actor_ids']);assert z.shape==(3,60,2) and np.isfinite(z).all();assert np.allclose(z[0],np.array(q)[:,:2]);r['arms']['A']['center_xy_m'][40][1]=[1000.,1000.];zz=free_mean(m,frames(r,'A')[:1],q,maps,r['actor_ids']);assert np.array_equal(z,zz)

def test_prep_input_target_independence():
    g=make_game(34000);r=dict(source=source_of(g),preparation_intervals={str(i)+':'+a:['0','1/2'] for i in g.root for a in g.task.allowed_routes},targets={'viable':True});a=features(r);r['targets']={'viable':False};assert a==features(r);b=features(r,False);assert a[:-24]==b[:-24] and not any(b[-24:])

def test_native_no_permission_promotion():
    r=dict(training_allowed=False,online_allowed=False,formal_sc=False,general_deferral=None);r['digest']=canonical_digest(r);check_row(r);r['training_allowed']=True;r['digest']=canonical_digest({k:v for k,v in r.items() if k!='digest'})
    with pytest.raises(ValueError):check_row(r)
