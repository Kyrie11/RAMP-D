import itertools,math,copy
import pytest,torch
from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
from rampd_core.learning.resource_partial_labels import sampled_exit_receipt,paired_cdf_bounds,joint_capacity_bounds
from rampd_core.learning.task_world_selection import resource_event_mass
from rampd_core.learning.resource_search_value import adaptive_bundle_cell
from rampd_core.continuous_resource_contract import possible_intervals


def test_track_contract_transform_mask_and_no_future():
 def a(i,x,y,h):return dict(id=i,category='vehicle',state=[x,y,h,0.,1.,4.,2.])
 fs=[dict(time_s=0.,actors=[a('e',10.,20.,math.pi/2),a('old',10.,21.,0.)]),dict(time_s=.2,actors=[a('e',10.,21.,math.pi/2),a('n',10.,23.,math.pi/2)])];maps=[dict(id='lane',kind='lane',start=[10.,20.],end=[10.,24.],successors=0,predecessors=0)]
 x,r=build_track_inputs(fs,'e',maps,horizon=2,history_steps=3,mode='TRACKED_PUBLIC',cutoff_time_s=.2);assert r['actor_ids']==['e','n'] and r['not_observed_in_current_frame']==['old'] and not r['support_update_allowed'];assert x['history'][0,1,:,9].tolist()==[0,0,1];assert x['history'][0,0,1].abs().sum()==0;assert torch.allclose(x['history'][0,1,-1,:2],torch.tensor([2.,0.]),atol=1e-6);assert torch.allclose(local_candidate([(10.,22.,.1),(10.,23.,.2)],r,x['dt'])[0,:,:2],torch.tensor([[1.,0.],[2.,0.]]),atol=1e-6)
 bad=copy.deepcopy(fs);bad[-1]['future']={}
 with pytest.raises(ValueError):build_track_inputs(bad,'e',maps,mode='TRACKED_PUBLIC',cutoff_time_s=.2)
 bad=copy.deepcopy(fs);bad[-1]['time_s']=.25
 with pytest.raises(ValueError):build_track_inputs(bad,'e',maps,mode='TRACKED_PUBLIC',cutoff_time_s=.2)


def test_partial_exit_and_pair_bounds_exhaustive():
 for bits in itertools.product((None,False,True),repeat=5):
  concrete=list(itertools.product(*[(False,True) if b is None else (b,) for b in bits]));z=sampled_exit_receipt(bits)
  def exits(v):return [j for j,(a,b) in enumerate(zip(v,v[1:]),1) if a and not b]
  assert z['first_exit_allowed']==sorted({next(iter(exits(v)),0) for v in concrete});assert z['last_exit_if_end_clear']==sorted({max(exits(v),default=0) for v in concrete if not v[-1]});assert z['end_occupied_allowed']==sorted({v[-1] for v in concrete});b=[.1,.2,.3,.5];a=[.2,.25,.4,.6];vals=[sum((q-int(0<k<=j))**2-(p-int(0<k<=j))**2 for j,(p,q) in enumerate(zip(b,a),1))/4 for k in z['first_exit_allowed']];assert paired_cdf_bounds(b,a,z['first_exit_allowed'])==pytest.approx([min(vals),max(vals)])


def test_empty_roster_reentry_and_interval_union():
 assert joint_capacity_bounds({}, {},1,[1.],0.,roster_complete=True,horizon=3)['any_excess_probability_bounds']==[0.,0.];assert joint_capacity_bounds({}, {},1,[1.],0.,roster_complete=False,horizon=3)['any_excess_probability_bounds']==[0.,1.]
 r=dict(sampled_occupancy=[[True,False,True,False]],initial_occupied=[True],occupied_end=[False],never_occupied=[False],first_enter_bin=[2],first_release_bin=[1]);q=resource_event_mass({'r':r},[1.],0.)['r'];assert q['released_by'][0]==[1.,1.] and q['clear_sampled_suffix']==[[0.,0.],[0.,0.],[0.,0.],[1.,1.]] and q['reentry_after_release']==[1.,1.]
 rows=[dict(start=str(a),end=str(b),resources=[dict(id='r',possible_occupied=True)]) for a,b in [(3,4),(1,2),(2,3)]];assert possible_intervals(rows)=={'r':[['1','4']]}


def test_adaptive_resolves_known_prefix():
 a=((0.,0.),(0.,1.));b=((0.,0.),(0.,2.));c=((0.,1.),(0.,2.));rem=[('a',c),('b',c),('b',b)];scores={x:1. for x in rem};assert adaptive_bundle_cell(rem,[('a',a)],scores,('a','b'),1)==('b',b)


def test_native_first_certificate_and_10hz_numeric():
 import os,sys
 from pathlib import Path
 if not os.environ.get('RAMPD_INTERVAL_LIB'):pytest.skip('native required')
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
 from rampd_core.rolling_curve_planner import select_verified
 from rampd_core.curved_branch_reference import INITIAL
 from probe_continuous_resource_bridge import resource_scenarios
 from probe_rolling_curve_planner import candidates
 from replay_curved_execution import plant
 _,receipt,W=next(resource_scenarios());bank=candidates(tuple(W));r=select_verified(INITIAL,W,tuple(W),0,receipt,bank,stop_on_first=True)
 assert r['scope']=='FIRST_CERTIFIED_CANDIDATE_NOT_OPTIMAL' and r['selection_work']['stopped_on_first_certificate'] and r['selection_work']['unchecked_cells']>0 and set(r['policy'])==set(W)
 q=next(iter(r['policy'].values()));samples={};p,_=plant([0.,0.,0.,2.,0.,0.],q['path'][0],(0.,0.),q['certificates'][0],public_samples=samples);assert len(samples)==10 and samples[1.]==pytest.approx(p)
 with pytest.raises(ValueError):select_verified(INITIAL,W,tuple(W),0,receipt,bank,stop_on_first=True,feedback_selector=lambda rem,passed:('not_allowed',bank[0]))
