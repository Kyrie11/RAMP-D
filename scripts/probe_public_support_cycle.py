#!/usr/bin/env python3
"""Actual Native rolling public-support refresh on declared numeric plant.
No real roster, perception or actuator certification. A newly received actor
may invalidate a previously certified suffix. No hidden-world lookup online.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import ResourceExecution,verify_candidate
from rampd_core.curved_branch_reference import INITIAL
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from probe_multistage_velocity_planner import task_and_bank
from replay_curved_execution import plant

def run(out):
    task,bank=task_and_bank();results=[];start=100.;bounds={'other':dict(center_speed_cap_mps=.25,measurement_radius_m=.05,dimensions_upper_m=[4.,2.,2.],basis='DECLARED_TEST_BOUND')}
    for mode in ('far','near_birth','incomplete'):
        eng=ResourceExecution(task,INITIAL,[0.,0.,0.,2.,0.,0.]);reg=PublicTrackRegistry();records=[]
        while eng.offset<task['horizon']:
            k=eng.offset;t=start+k;roster=['ego','other'];x=eng.point
            def pkt(i,z,ts):return dict(actor=dict(id=i,category='vehicle',state=z),source_time_s=ts,received_time_s=ts,channel='EGO_LOCALIZATION' if i=='ego' else 'DECLARED_VISIBILITY')
            packets=[pkt('ego',[x[0],x[1],x[2],x[3],0.,4.,2.],t)]
            # New measurement at cycle 1 may contradict old declared support;
            # this is a deliberate fault injection, not a physically bounded transition.
            if k==0:packets.append(pkt('other',[40.,0.,0.,0.,0.,4.,2.],t))
            if k==1 and mode=='near_birth':
                roster.append('new');bounds_now={**bounds,'new':bounds['other']};packets.append(pkt('new',[x[0]+3.,0.,0.,0.,0.,4.,2.],t))
            else:bounds_now=bounds
            reg.update(packets,t);old=eng.prior is not None;binding=eng.refresh_public_support(reg.snapshot(),bounds_now,cutoff=t,mission_start=start,roster=roster,roster_complete=not (k==1 and mode=='incomplete'),ego_id='ego',frame='DECLARED_TASK_LOCAL_METRES')
            assert eng.prior is None
            r=eng.plan([p[k:] for p in bank],first=True);row=dict(offset=k,binding=binding['status'],status=r['status'],prior_invalidated=old,checks=r['checks'],integrations=r['integrations'],task_digest=eng.identity,policy=r['policy']);records.append(row)
            if not r['policy']:break
            for w,z in r['policy'].items():assert verify_candidate(eng.task,eng.initial,z['path'],z['certificates'],w,k)['status']=='PASS'
            end,_=plant(eng.point,r['control'],(0.,0.),r['certificate']);eng.observe(k+1,end,task['worlds']['0']['observations'][k])
        results.append(dict(mode=mode,completed=eng.offset==task['horizon'],records=records))
    summary=dict(scope='DECLARED_PUBLIC_SUPPORT_NUMERIC_CYCLE_NOT_REAL_SC',modes=[dict(mode=r['mode'],completed=r['completed'],cycles=len(r['records']),last=r['records'][-1]['status']) for r in results],physical_authorization=False,training_allowed=False)
    out.mkdir(parents=True,exist_ok=False);(out/'episodes.json').write_text(json.dumps(results,allow_nan=False));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
