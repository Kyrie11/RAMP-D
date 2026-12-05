#!/usr/bin/env python3
"""Actual search operations + offline progress Teacher, separate scopes.
Only previously revealed outcomes form the online features. Cost includes
candidate integration/replay, not total cycle time or final authorization.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.multistage_search_value import discovery_targets
from rampd_core.datasets.split_manifest import canonical_digest

def path(p):return tuple(tuple(u) for u in p)
def run(source,out):
 p=source/'families.json';families=json.loads(p.read_text());h=hashlib.sha256(p.read_bytes()).hexdigest();rows=[]
 for f in families:
  t=f['task'];support=tuple(t['worlds']);ref={(r['world'],path(r['path'])):r['status'] for r in f['reference_records']}
  if len(ref)!=len(support)*len(f['bank']) or set(ref)!={(w,path(p)) for w in support for p in f['bank']}:raise ValueError('incomplete candidate table')
  schedules=[('full_reference',f['reference_records'])]+[(r['mode'],r['records']) for r in f['results'] if 'records' in r]
  for mode,records in schedules:
   observed={};seen=[]
   for k,r in enumerate(records):
    c=(r['world'],path(r['path']));v=r['status'];n=r['new_integrations'];cp=r['cached_prefix'];sec=r['cell_seconds']
    if c in observed or c not in ref or (v!=ref[c] and r.get('reason')!='INTEGRATION_OR_BUDGET') or type(n)!=int or type(cp)!=int or min(n,cp)<0 or n+cp>len(c[1]) or not math.isfinite(sec) or sec<0:raise ValueError('operation receipt')
    # Progress target only for exact actual outcomes matching reference. An
    # UNKNOWN budget/integration attempt is cost evidence, not physical FAIL.
    _,targets=discovery_targets(t,support,ref,set(observed));y=targets.get(c) if all(ref[x]==z for x,z in observed.items()) and v==ref[c] else None
    row=dict(schema='rampd.search_work.review.v1',family=f['family'],task_digest=canonical_digest(t),mode=mode,step=k,inputs=dict(world=c[0],path=c[1],observed=list(seen),cached_prefix=cp),targets=dict(new_integrations=n,cell_seconds=sec,discovery_progress=None if y is None else y['discovery_progress'],verifier_status=v),source_sha256=h,training_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);rows.append(row);observed[c]=v;seen.append(dict(world=c[0],path=c[1],status=v))
 out.mkdir(parents=True,exist_ok=False);p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));s=dict(scope='ACTUAL_CANDIDATE_WORK_AND_OFFLINE_DISCOVERY_NOT_GENERAL_TRAINING',rows=len(rows),families=len(families),progress_known=sum(r['targets']['discovery_progress'] is not None for r in rows),progress_positive=sum(r['targets']['discovery_progress']==1 for r in rows),modes=sorted({r['mode'] for r in rows}),rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
