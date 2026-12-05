#!/usr/bin/env python3
"""Index scoped task-execution smoke evidence. Not a production dataset loader.
Targets and provenance are separated; no implied permission to train or authorize.
Run the independent source audits first. No new real labels are fabricated here.
"""
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.resource_sequence_contract import sequence_receipt
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def run(a):
    rows=[];sources={}
    def read(path):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest();return raw
    def js(path):return json.loads(read(path))
    def lines(path):return [json.loads(x) for x in read(path).splitlines() if x.strip()]
    def add(kind,group,identity,target,scope):
        rows.append(dict(kind=kind,group=group,identity=identity,target=target,scope=scope,training_allowed=False,formal_sc=False,online_allowed=False))
    v=js(a.velocity/'summary.json');t=js(a.velocity/'task.json');r=js(a.velocity/'root.json');audit=js(a.audit)
    for name,h in v['hashes'].items():
        if hashlib.sha256(read(a.velocity/name)).hexdigest()!=h:raise ValueError('velocity source identity')
    if audit['episodes']!=v['episodes'] or audit['cycles']!=v['cycles'] or audit['exact_inherited']!=v['inherited']:raise ValueError('audit counts mismatch')
    for z in r['full']['records']:
        s=z['status'];safe=z.get('physical_prefix_certified',False)
        add('candidate','velocity4_one_family',dict(world=z['world'],path=z['path'],task_digest=digest(t['task'])),dict(candidate_completion=1 if s=='PASS' else 0 if s=='FAIL' else None,physical_path_certified=True if safe else None,physical_margin_proxy=z.get('margin') if safe else None,verifier_status=s),'FIXED_DECLARED_PATH_NOT_TASK_VIABILITY_OR_OPTIMAL_MARGIN')
    sr=js(a.search/'summary.json');ss=lines(a.search/'teacher.jsonl')
    if len(ss)!=sr['teacher_rows']:raise ValueError('search count mismatch')
    for z in ss:
        y=z['target']
        if y['discovery_progress']!=y['remaining_before']-y['remaining_after']:raise ValueError('discovery arithmetic')
        add('search','velocity4_one_family',dict(trace=z['trace'],observed=z['observed'],world=z['world'],path=z['path']),y,'FIXED_TABLE_DISCOVERY_NOT_PHYSICAL_INFEASIBILITY')
    for z in sr['observation_grid']:
        add('receipt_grid','velocity4_one_family',dict(receipt_grid=z['receipt_grid']),dict(bank_completion=1 if z['certified'] else None),'NOT_GENERAL_DEFERRAL')
    sq=js(a.sequence/'summary.json');rr=lines(a.sequence/'carla_sequence_rows.jsonl')
    if len(rr)!=sq['carla_rows'] or sq['proxy_mismatch']!=0:raise ValueError('sequence receipt')
    for z in rr:
        y=sequence_receipt(z['sampled_contact']);
        if any(z[k]!=val for k,val in y.items()):raise ValueError('sequence labels differ')
        add('sampled_resource','carla_one_site',dict(arm=z['arm'],actor=z['actor'],resource=z['resource'],sample_times_s=z['sample_times_s']),dict(sampled_contact=z['sampled_contact'],**y),'SAMPLED_CONTACT_NOT_PERMISSION_OR_CONTINUOUS_CLEARANCE')
    ds=js(a.delivery/'summary.json');dd=lines(a.delivery/'rows.jsonl')
    if len(dd)!=ds['rows'] or ds['future_arrival_replay_pass']!=len(dd):raise ValueError('delivery receipt')
    for z in dd:
        if z['independent_support_removed']:raise ValueError('delivery changed support')
        add('public_delivery','carla_one_site',dict(arm=z['arm'],mode=z['mode'],cutoff=z['cutoff'],public_frame_digest=z['public_frame_digest']),dict(current_target=z['current_target'],last_measurement=z['last_measurement']),'DECLARED_DELIVERY_NOT_ACTUAL_DETECTOR')
    a.output.mkdir(parents=True,exist_ok=False);p=a.output/'rows.jsonl';p.write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in rows));summary=dict(scope='REVIEW_INDEX_ONLY_SOURCE_AUDITS_REQUIRED_NO_PRODUCTION',rows=len(rows),counts=dict(Counter(z['kind'] for z in rows)),groups=dict(Counter(z['group'] for z in rows)),source_sha256=sources,rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training_allowed=False,formal_sc=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('velocity','audit','search','sequence','delivery','output'):p.add_argument('--'+k,type=Path,required=True)
 run(p.parse_args())
