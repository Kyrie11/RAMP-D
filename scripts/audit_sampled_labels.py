#!/usr/bin/env python3
import argparse,sys,json
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.sampled_label_contract import enrich_geometry
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);stats=Counter()
with (a.output/'labels.jsonl').open('w') as f:
 for line in a.source.open():
  r=json.loads(line);q=enrich_geometry(r);stats['scenes']+=1;stats['missing_static_digest']+=q['static_map_digest'] is None;stats['births_unmodelled']+=len(q['future_births_unmodelled']);stats['signal_changes']+=sum(x['first_sampled_change'] is not None for x in r['signal_transitions']);stats['signal_lanes']+=len(r['signal_transitions'])
  for actor in q['actors']:
   stats.update('transition_'+str(x) for x in actor['sampled_transition']);stats['first_contact_informative']+=actor['first_future_contact']['known']
  f.write(json.dumps(q,allow_nan=False)+'\n')
(a.output/'summary.json').write_text(json.dumps(stats,indent=2));print(stats)
