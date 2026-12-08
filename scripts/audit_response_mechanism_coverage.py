#!/usr/bin/env python3
"""Two sources, never pooled: explicit unit-step mechanism stress; audited SUMO
sampled kinematic conditions. No fabricated driver reaction or legal entry labels.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.response_four_layer import configs,IDS,DT
from rampd_core.datasets.joint_response_reference import rollout
from rampd_core.datasets.response_episode_views import risk_windows,summarize_windows
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from audit_sumo_pair_evidence import audit


def path_stats(occupancy,moving):
    e=sum(not x and y for x,y in zip(occupancy,occupancy[1:]));x=sum(x and not y for x,y in zip(occupancy,occupancy[1:]));
    # Count reentries after an observed exit; initial occupancy is handled.
    seen_exit=False;reentry=0
    for a,b in zip(occupancy,occupancy[1:]):
        if a and not b:seen_exit=True
        if not a and b and seen_exit:reentry+=1
    return dict(entries=e,exits=x,reentries=reentry,moving_to_stopped=sum(a and not b for a,b in zip(moving,moving[1:])))


def declared_stress():
    # Distinct declared mechanisms; not additional independent real data and
    # never consumed by v1 profile-age/Hazard trainer.
    for f in (6,7,8):
        for wait in (0,8):
            c=configs(f)[0]
            for mechanism in ('reference','long_wait','no_move','pause_restart','blocked_after_release','entry_gate_wait'):
                tick=0
                def policy(fs):
                    nonlocal tick
                    k=tick;tick+=1
                    if mechanism=='no_move':return [True,False,False,False]
                    if mechanism=='entry_gate_wait':return [True]+[not bool(x[7]) for x in fs[1:]]
                    if mechanism=='pause_restart':return [True,k%14<7,k%11<6,k%17<7]
                    # Follower may become blocked after its eligibility started;
                    # long wait plus moving/paused leading actor.
                    return [True,k%16<8,True,k%23>=18]
                cfg=dict(c)
                if mechanism=='long_wait':cfg['reaction']=[0,12,16,22]
                r=rollout(**cfg,wait=wait,policy=None if mechanism in ('reference','long_wait') else policy)
                fr=r['frames'];times=[k*DT for k in range(len(fr))]
                for j,actor in enumerate(IDS[1:],1):
                    # Start-of-interval risk: eligible and previous action zero.
                    # Last frame's action not used without the end knot.
                    risk=[bool(z['eligible'][j] and not z['features'][j][1]) for z in fr[:-1]]
                    action=[bool(z['actions'][actor]) for z in fr[:-1]]
                    occ=[bool(z['occupancy'][actor]) for z in fr];episodes=risk_windows(times,risk,action,previous_condition=False)
                    # Feature cap is not elapsed time; show why v1 cannot
                    # distinguish long waiting age by itself.
                    capped=sum(risk[k] and fr[k]['features'][j][0]>=1 for k in range(len(risk)))
                    yield dict(domain='DECLARED_MECHANISM_STRESS_NOT_TRAINING',mechanism=mechanism,family=f,arm=wait,actor_id=actor,source_digest=r['digest'],episodes=episodes,statistics=path_stats(occ,action),capped_age_risk_steps=capped,training_allowed=False,formal_sc=False,online_allowed=False)


def sumo_rows(directory,region,clearance):
    report,labels=audit(directory,region=region);L=labels['vehicle_length_m'];dt=labels['dt'];mg=report['min_gap_m'];history=labels['history'];
    if any(report['collision_samples'].values()):raise ValueError('colliding SUMO pair remains review-only; reject coverage export')
    for arm in ('A','B'):
        z=labels['arms'][arm];traj=z['trajectory'];n=len(traj['ego']);times=[k*dt for k in range(n)]
        for actor,leader in [('B','ego'),('C','B')]:
            def cond(a,b):return bool(a[1]<.3 and b[0]-a[0]-L>=mg+clearance)
            risk=[cond(a,b) for a,b in zip(traj[actor][:-1],traj[leader][:-1])]
            # A speed-threshold crossing, not a distance-threshold event or
            # actual controller eligibility; no human perception inferred.
            event=[bool(x[1]>=.3) for x in traj[actor][1:]]
            prev=None if not history or len(history)<2 else cond(history[-2]['state'][actor],history[-2]['state'][leader])
            eps=risk_windows(times,risk,event,previous_condition=prev)
            yield dict(domain='SUMO_SAMPLED_GAP_AND_LOW_SPEED_PROXY_REVIEW',mechanism='shared_hold' if labels.get('shared_hold_ticks') else 'delayed_release',family=f"sumo_queue_seed_{labels['seed']}",pair_id=labels['digest'],seed=labels['seed'],arm=arm,actor_id=actor,source_digest=labels['digest'],source_summary_sha256=file_sha(Path(directory)/'summary.json'),condition=dict(initial_speed_below_mps=.3,net_gap_at_least_m=mg+clearance),episodes=eps,statistics=path_stats(z['sampled_occupancy'][actor],[x[1]>=.3 for x in traj[actor]]),training_allowed=False,formal_sc=False,online_allowed=False)


def run(out,sources=(),region=(80.,90.),clearance=.5):
    if not np.isfinite(clearance) or clearance<0:raise ValueError('gap margin')
    rows=list(declared_stress());seen=set()
    for d in sources:
        r=list(sumo_rows(d,region,clearance));key=r[0]['pair_id']
        if key in seen:raise ValueError('duplicate pair source')
        seen.add(key);rows+=r
    summary={}
    for domain,mechanism in sorted({(r['domain'],r['mechanism']) for r in rows}):
        a=[r for r in rows if (r['domain'],r['mechanism'])==(domain,mechanism)];stats=Counter()
        for r in a:stats.update(r['statistics'])
        summary[domain+':'+mechanism]=dict(actor_arm_records=len(a),windows=summarize_windows([e for r in a for e in r['episodes']]),path_counts=dict(stats),capped_age_risk_steps=sum(r.get('capped_age_risk_steps',0) for r in a))
    out.mkdir(parents=True,exist_ok=False);p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));report=dict(scope='MECHANISM_COVERAGE_NOT_NEW_REAL_DRIVER_TRUTH',results=summary,actual_sumo_pairs=len(seen),rows_sha256=file_sha(p),training_allowed=False,formal_sc=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--sumo-source',nargs='*',type=Path,default=[]);p.add_argument('--region',nargs=2,type=float,default=(80.,90.));p.add_argument('--clearance',type=float,default=.5);a=p.parse_args();print(json.dumps(run(a.output,a.sumo_source,a.region,a.clearance),indent=2))
