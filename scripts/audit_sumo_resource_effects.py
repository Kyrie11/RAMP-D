#!/usr/bin/env python3
"""Re-audit A/AA/B source bytes and derive sampled resource-run evidence.
Counts are sampled knots, not continuous occupation durations. Distinguish
anchor overlap and endpoint censoring. Group by seed across gap conditions.
"""
import argparse,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from audit_sumo_pair_evidence import audit


def occupancy_runs(bits):
    if not bits or any(type(x) is not bool for x in bits):raise ValueError('sampled occupancy bits')
    runs=[];start=None
    for j,x in enumerate(bits):
        if x and start is None:start=j
        if not x and start is not None:
            runs.append(dict(first_occupied=start,last_occupied=j-1,first_known_free_after=j,anchor_overlap=start==0,right_censored=False));start=None
    if start is not None:runs.append(dict(first_occupied=start,last_occupied=len(bits)-1,first_known_free_after=None,anchor_overlap=start==0,right_censored=True))
    return runs


def run(sources,out,region):
    rows=[];seen=set()
    for d in sources:
        report,e=audit(d,region=region);s=json.loads((d/'summary.json').read_text());key=(s['seed'],e['source_hashes']['A.json'],e['source_hashes']['B.json'])
        if key in seen:raise ValueError('duplicate pair')
        seen.add(key);actors={}
        for i in ('ego','B','C'):
            aa,bb=(e['arms'][arm]['sampled_occupancy'][i] for arm in ('A','B'));ra,rb=occupancy_runs(aa),occupancy_runs(bb)
            # Occupancy at sampled times is the only fact. No continuous dwell claim.
            actors[i]=dict(effect=report['effect'][i],A_runs=ra,B_runs=rb,A_occupied_knots=sum(aa),B_occupied_knots=sum(bb),occupancy_changed_knots=sum(x!=y for x,y in zip(aa,bb)),A_any_occupancy=any(aa),B_any_occupancy=any(bb))
        r=dict(schema='rampd.sumo_resource_pair_review.v1',pair_digest=e['digest'],seed=s['seed'],family=f"sumo_queue_seed_{s['seed']}",requested_gap=s.get('net_gap_m'),actual_gaps=report['initial_gaps_m'],settle_steps=s.get('settle_steps',0),step_s=e['dt'],region=e['region'],actors=actors,collision_samples=report['collision_samples'],training_allowed=False,formal_sc=False);r['digest']=canonical_digest(r);rows.append(r)
    if not rows:raise ValueError('empty')
    groups=[]
    for gap in sorted({r['requested_gap'] for r in rows},key=lambda x:-1 if x is None else x):
        rr=[r for r in rows if r['requested_gap']==gap];actors={}
        for i in ('ego','B','C'):
            effects=[r['actors'][i] for r in rr];delays=[x['effect']['hit_delay_s'] for x in effects if x['effect']['hit_delay_s'] is not None]
            actors[i]=dict(hit_delays=delays,mean_hit_delay_s=statistics.mean(delays) if delays else None,mean_final_position_delta_m=statistics.mean(x['effect']['B_minus_A_final_m'] for x in effects),A_occupied=sum(x['A_any_occupancy'] for x in effects),B_occupied=sum(x['B_any_occupancy'] for x in effects),A_occupied_knots=sum(x['A_occupied_knots'] for x in effects),B_occupied_knots=sum(x['B_occupied_knots'] for x in effects))
        groups.append(dict(requested_gap=gap,pairs=len(rr),actual_gaps=[r['actual_gaps'] for r in rr],actors=actors))
    out.mkdir(parents=True,exist_ok=False);f=out/'rows.jsonl';f.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));res=dict(scope='SAMPLED_SUMO_RESOURCE_PROXY_NOT_CONTINUOUS_DURATION_OR_REAL_DRIVER',pairs=len(rows),seed_families=len({r['family'] for r in rows}),groups=groups,rows_sha256=file_sha(f),formal_sc=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));print(json.dumps(res,indent=2));return res

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',nargs='+',type=Path,required=True);p.add_argument('--region',nargs=2,type=float,default=[80.,90.]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output,a.region)
