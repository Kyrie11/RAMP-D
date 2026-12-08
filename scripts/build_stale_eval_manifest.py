#!/usr/bin/env python3
"""Build fresh official validation for the fixed-cohort audit, not training."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import cache_metadata
from rampd_core.datasets.stale_evaluation_manifest import fresh_manifest,validation_partition
from rampd_core.datasets.split_manifest import canonical_digest

def main(a):
    base,_,_=cache_metadata(a.cache)
    prior=[json.loads(p.read_text()) for p in a.exclude_manifest]
    out=fresh_manifest(base,validation_limit=a.validation_limit,max_shards=a.max_shards,exclude_manifests=prior)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(dict(validation=len(validation_partition(base,out)[0]),excluded=len(out['excluded_validation_records']),manifest_sha256=canonical_digest(out),training_allowed=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--exclude-manifest',type=Path,action='append',default=[]);p.add_argument('--validation-limit',type=int,default=600);p.add_argument('--max-shards',type=int,default=30);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
