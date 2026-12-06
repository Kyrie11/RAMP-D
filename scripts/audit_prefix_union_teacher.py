#!/usr/bin/env python3
"""Offline comparison on the complete finite verifier table; no online policy."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.multistage_search_value import minimum_bundle,minimum_prefix_bundle

def run(source):
 p=source/'families.json';rows=[]
 for f in json.loads(p.read_text()):
  t=f['task'];ws=tuple(t['worlds']);v={(r['world'],tuple(tuple(u) for u in r['path'])):r['status'] for r in f['reference_records']};bank=[tuple(tuple(u) for u in p) for p in f['bank']]
  if set(v)!={(w,p) for w in ws for p in bank}:raise ValueError('incomplete finite table')
  a=minimum_bundle(t,ws,{c:1.+len(c[1]) for c,s in v.items() if s=='PASS'});b=minimum_prefix_bundle(t,ws,v)
  if a:
   prefixes={p[:k] for p in a[1].values() for k in range(1,len(p)+1)};actual=len(ws)+len(prefixes)
   if b['cost']>actual:raise ValueError('union teacher inconsistent')
  else:actual=None
  rows.append(dict(family=f['family'],additive_proxy_cost=a[0] if a else None,additive_policy_union_cost=actual,union_oracle=b))
 return dict(scope='FINITE_OFFLINE_ORACLE_COST_NOT_ONLINE_ADAPTIVE_OPTIMALITY',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),families=rows,training_allowed=False,formal_sc=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print([(x['family'],x['additive_proxy_cost'],x['additive_policy_union_cost'],x['union_oracle'].get('cost')) for x in r['families']])
