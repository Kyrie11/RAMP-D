#!/usr/bin/env python3
"""Exact ambiguity diagnostic from predeclared initial ACK support, not a fitted oracle."""
import argparse,json,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.shared_resource_scenario import simulate,audit
from rampd_core.datasets.shared_resource_labels import declared_marked_model_rows
from rampd_core.datasets.public_protocol_reference import public_frame

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);reports=[]
 for seed in range(9):
  groups=collections.defaultdict(list)
  for delay in (0,2,5,8):
   r=simulate(seed=seed,initial_ack_delay_ticks=delay);assert audit(r)['ok'];labels=declared_marked_model_rows(r,split='training' if seed<6 else 'validation');prefix=[]
   for k,(row,q,_) in enumerate(labels):
    prefix.append(public_frame(r['frames'][k]));groups[tuple(prefix)].append((delay,q['event_time'],q['event_next_direction'],q['observation_time'],q['observation_next_permit']))
  amb=[g for g in groups.values() if len({(v[1],v[2]) for v in g})>1];reports.append(dict(seed=seed,rows=sum(map(len,groups.values())),unique_prefixes=len(groups),ambiguous_event_rows=sum(map(len,amb)),examples=[g for g in amb[:3]]))
 (a.output/'summary.json').write_text(json.dumps({'scope':'DECLARED_ACK_SUPPORT_NOT_ONLINE_TRUE_WORLD','families':reports,'ambiguous_event_rows':sum(r['ambiguous_event_rows'] for r in reports),'formal_sc':False},indent=2));print(sum(r['ambiguous_event_rows'] for r in reports))
if __name__=='__main__':main()
