#!/usr/bin/env python3
"""Exact-record lineage firewall for a candidate fresh development manifest.
Checks all explicitly supplied earlier manifests. Cannot prove log-family
independence or completeness of the supplied historical list.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import validate_manifest
from rampd_core.datasets.factual_dataset import file_sha


def audit(candidate,history):
    if not history:raise ValueError('supply all known historical manifests')
    cm=json.loads(candidate.read_text());counts=validate_manifest(cm);old={};dig={};loc={};roles={};hashes=[]
    for p in history:
        m=json.loads(p.read_text());validate_manifest(m);hashes.append(file_sha(p))
        if Path(m['root']).resolve()!=Path(cm['root']).resolve():raise ValueError('source root mismatch')
        for r in m['records']+m.get('excluded_validation_records',[]):
            i,h,k=r['scenario_id'],r['record_sha256'],(r['shard'],r['record_index'])
            if old.get(i,(h,k))!=(h,k) or dig.get(h,i)!=i or loc.get(k,i)!=i:raise ValueError('historical identity drift')
            old[i]=(h,k);dig[h]=i;loc[k]=i;roles.setdefault(i,set()).add(r['split'])
    if any(len(s)>1 for s in roles.values()):raise ValueError('historical split overlap')
    reused_train=0
    for r in cm['records']:
        i,h,k=r['scenario_id'],r['record_sha256'],(r['shard'],r['record_index']);prior=i in old or h in dig or k in loc
        if prior and (old.get(i)!=(h,k) or dig.get(h)!=i or loc.get(k)!=i):raise ValueError('candidate identity drift')
        if prior and (r['split']=='validation' or roles[i]!={'training'}):raise ValueError('previously inspected or cross-role record reused: '+i)
        reused_train+=int(prior)
    return dict(scope='EXPLICIT_MANIFEST_EXACT_ID_HASH_LOCATION_ONLY',candidate_sha256=file_sha(candidate),historical_sha256=hashes,counts=counts,historical_identities=len(old),reused_training=reused_train,fresh_validation_exact_records=counts['validation'],parent_log_independence_verified=False,history_list_complete_not_verified=True,training_allowed=False,formal_sc=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--historical-manifest',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.candidate,a.historical_manifest)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(r)
