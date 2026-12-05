import json,sys
from fractions import Fraction as Q
from pathlib import Path
import pytest
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry

def test_native_public_resource_support():
 from rampd_core.public_reachability import public_resource_support
 r=PublicTrackRegistry();a=dict(id='target',category='vehicle',state=[0.,0.,0.,1.,0.,4.,2.]);r.update([dict(source_time_s=0.,received_time_s=0.,actor=a,channel='TRACK_MEASUREMENT')],2.)
 poly={'r':[(7.,-1.),(8.,-1.),(8.,1.),(7.,1.)]};bound={'target':dict(center_speed_cap_mps=2.,measurement_radius_m=.1,dimensions_upper_m=[4.,2.,2.],basis='declared test')}
 def run(t,roster=('target',),complete=True,b=bound):return public_resource_support(r.snapshot(),poly,{},t,t+1,b,roster=roster,roster_complete=complete,step=Q(1,2))
 assert not run(Q(2))['slabs'][-1]['clear']['r']
 assert run(Q(0))['slabs'][0]['clear']['r'] # snapshot measurement at zero, test early bound
 assert all(x['upper']['r'] is None for x in run(Q(2),complete=False)['slabs'])
 assert all(x['upper']['r'] is None for x in run(Q(2),roster=('target','unseen'))['slabs'])
 assert all(x['upper']['r'] is None for x in run(Q(2),b={})['slabs'])
 with pytest.raises(ValueError):run(Q(2),b={'target':dict(bound['target'],dimensions_upper_m=[3.,2.,2.])})

def test_receipt_reject_nan_duplicate(tmp_path):
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
 from audit_world_resource_paths import run
 row=dict(model='base',arm='a',anchor=1,key='r:1',initial_truth=False,occupied_end_truth=False,enter_truth=0,release_truth=0,sampled_contact_truth=[False,False],weights=[1.],world_ids=['w'],world_occupancy=[[False,False]],occupancy_prob=[0.,0.],enter_cdf=[0.],release_cdf=[0.],reentry_probability=0.,clear_suffix_truth=[True,True],clear_suffix_probability=[1.,1.])
 f=tmp_path/'rows.jsonl';f.write_text(json.dumps(row)+'\n');assert run(tmp_path)['represented_union_clearance']['base']['false_clear']==0
 f.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n');
 with pytest.raises(ValueError):run(tmp_path)
 row['occupancy_prob'][0]=float('nan');f.write_text(json.dumps(row)+'\n')
 with pytest.raises(ValueError):run(tmp_path)
