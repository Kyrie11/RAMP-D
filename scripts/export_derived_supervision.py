#!/usr/bin/env python3
import argparse,json,sys
from collections import Counter
from pathlib import Path
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.derived_supervision import factual_motion_rows,raw_geometry_labels,factual_deceleration_rows,raw_sampled_speed_rows
from rampd_core.datasets.factual_dataset import load_cache
from rampd_core.datasets.split_manifest import stream_records

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--manifest',type=Path);g.add_argument('--inventory',type=Path);p.add_argument('--limit',type=int,default=50);p.add_argument('--raw-split',choices=['training','validation']);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not (a.cache or a.manifest or a.inventory) or a.limit<1:raise ValueError('source/limit')
 a.output.mkdir(parents=True,exist_ok=False);summary={}
 if a.cache:
  sets,s=load_cache(a.cache);summary['cache_manifest']=s['manifest_sha256'];summary['motion']={}
  summary['deceleration']={}
  for split,rows in sets.items():
   counts=Counter()
   with (a.output/(split+'_motion.jsonl')).open('w') as f:
    for r in rows:
     for q in factual_motion_rows(r):counts[q['kind']]+=1;f.write(json.dumps(q,allow_nan=False)+'\n')
   summary['motion'][split]=dict(counts)
   c=Counter()
   with (a.output/(split+'_deceleration.jsonl')).open('w') as f:
    for r in rows:
     for q in factual_deceleration_rows(r):
      c['known' if q['known'] else 'unknown']+=1;c['positive']+=q['deceleration_proxy'] is True;c['partial_known']+=q['known'] and not q['fully_observed'];f.write(json.dumps(q,allow_nan=False)+'\n')
   summary['deceleration'][split]=dict(c)
 if a.manifest or a.inventory:
  records=stream_records(json.loads(a.manifest.read_text())) if a.manifest else json.loads(a.inventory.read_text())['records'];records=(r for r in records if a.raw_split is None or r['scene']['manifest']['split']==a.raw_split);counts=Counter();seen=set()
  with (a.output/'geometry_signal.jsonl').open('w') as f,(a.output/'raw_speed_drop.jsonl').open('w') as speed:
   for r in islice(records,a.limit):
    q=raw_geometry_labels(r);sid=q['scenario_id'];
    if sid in seen:raise ValueError('duplicate source scene')
    seen.add(sid)
    for v in raw_sampled_speed_rows(r):counts['raw_speed_known']+=v['known'];counts['raw_speed_positive']+=v['speed_drop_proxy'] is True;speed.write(json.dumps(v,allow_nan=False)+'\n')
    counts['scenes']+=1;counts['resource_scenes']+=q['resource_id'] is not None;counts['signal_lanes']+=len(q['signal_transitions']);counts['signal_changes']+=sum(x['first_sampled_change'] is not None for x in q['signal_transitions']);counts['sampled_known']+=sum(v is not None for x in q['occupancy'] for v in x['sampled_contact']);counts['sampled_occupied']+=sum(v is True for x in q['occupancy'] for v in x['sampled_contact']);counts['sampled_unknown']+=sum(v is None for x in q['occupancy'] for v in x['sampled_contact']);f.write(json.dumps(q,allow_nan=False)+'\n')
  summary['raw']=dict(counts)
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
