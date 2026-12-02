#!/usr/bin/env python3
"""Expand the exact-ID audited raw roster, preserving prior validation exclusions.
Not a geographical / log-family independence proof. No training authorization.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import extend_training_manifest,replace_validation_manifest,validate_manifest,canonical_digest
DEFAULT='/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario'
def main():
    p=argparse.ArgumentParser();p.add_argument('--base-manifest',type=Path,required=True);p.add_argument('--scenario-root',default=DEFAULT);p.add_argument('--train-limit',type=int,required=True);p.add_argument('--validation-limit',type=int,required=True);p.add_argument('--max-shards',type=int,default=40);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    m=json.loads(a.base_manifest.read_text());validate_manifest(m)
    if Path(m['root']).resolve()!=Path(a.scenario_root).resolve():raise ValueError('root mismatch')
    if a.output.exists():raise FileExistsError(a.output)
    m=extend_training_manifest(m,train_limit=a.train_limit,max_shards=a.max_shards)
    m=replace_validation_manifest(m,validation_limit=a.validation_limit,max_shards=a.max_shards)
    counts=validate_manifest(m);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(m,f,indent=2,allow_nan=False)
    print(json.dumps(dict(counts=counts,prior_validation_excluded=len(m.get('excluded_validation_records',[])),manifest_digest=canonical_digest(m),scope='EXACT_ID_DISJOINT_NOT_LOG_FAMILY',training_allowed=False)))
if __name__=='__main__':main()
