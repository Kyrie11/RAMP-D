#!/usr/bin/env python3
"""Replay audited raw manifest, write v2 review-only response rows and hashes."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.response_evidence import response_rows,support_outcome,replay_cutoffs
from rampd_core.datasets.split_manifest import stream_records
from rampd_core.datasets.factual_dataset import file_sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--rolling-stride',type=int,help='offline anchor stride in samples, same scene split');a=p.parse_args()
    if a.limit is not None and a.limit<1 or a.rolling_stride is not None and a.rolling_stride<1:raise ValueError('limit/stride')
    m=json.loads(a.manifest.read_text());records=stream_records(m);a.output.mkdir(parents=True,exist_ok=False);counts=Counter();scenes=0;anchors=0;no_anchor=0
    path=a.output/'response_v2.jsonl'
    with path.open('x') as f:
        for record in records if a.limit is None else islice(records,a.limit):
            scenes+=1
            n=0
            for replay in replay_cutoffs(record,stride=a.rolling_stride):
                n+=1;anchors+=1
                for row in response_rows(replay):
                    label=support_outcome(row['offline_reference']['targets']['first_sampled_start']);counts[f"{row['split']}/{label}"]+=1;f.write(json.dumps(row,allow_nan=False)+'\n')
            no_anchor+=not n
    if a.limit is None and scenes!=len(m['records']):raise ValueError('incomplete raw replay')
    summary=dict(status='REVIEW_ONLY_RAW_REPLAY_COMPLETE',scenes=scenes,anchors=anchors,scenes_without_full_horizon=no_anchor,rolling_stride=a.rolling_stride,counts=dict(counts),manifest_sha256=file_sha(a.manifest),output_sha256=file_sha(path),training_allowed=False,formal_sc=False)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
