#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.public_map_context import map_relations,temporal_lane_hypotheses
from rampd_core.datasets.split_manifest import stream_records

def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--inventory',type=Path);g.add_argument('--manifest',type=Path);p.add_argument('--temporal-association',action='store_true');p.add_argument('--limit',type=int,default=50);p.add_argument('--output',required=True,type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 rows=json.loads(a.inventory.read_text())['records'] if a.inventory else stream_records(json.loads(a.manifest.read_text()));fn=temporal_lane_hypotheses if a.temporal_association else map_relations;out=[fn(r) for r in islice(rows,a.limit)];actors=[i for r in out for i in r['actors']];summary=dict(scenes=len(out),actors=len(actors),with_lane_hypothesis=sum(bool(i['lane_hypotheses']) for i in actors),ambiguous=sum(len(i['lane_hypotheses'])>1 for i in actors),with_static_stop_link=sum(any(q['static_stop_sign_ids'] for q in i['lane_hypotheses']) for i in actors),with_public_signal=0,scope='STATIC_MAP_CURRENT_LOGGED_STATE_ONLY')
 (a.output/'sidecar.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in out));(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':main()
