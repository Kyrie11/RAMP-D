#!/usr/bin/env python3
"""Grow training roster without replacing validation or prior exclusions."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import extend_training_manifest,validate_manifest,canonical_digest
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-manifest',type=Path,required=True);p.add_argument('--train-limit',type=int,required=True);p.add_argument('--max-shards',type=int,default=100);p.add_argument('--output',type=Path,required=True);a=p.parse_args();base=json.loads(a.base_manifest.read_text());m=extend_training_manifest(base,train_limit=a.train_limit,max_shards=a.max_shards);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(m,f,indent=2,allow_nan=False)
    print(dict(counts=validate_manifest(m),digest=canonical_digest(m),scope='EXACT_ID_DISJOINT_NOT_GLOBAL_LOG_FAMILY'))
