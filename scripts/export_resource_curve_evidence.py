#!/usr/bin/env python3
"""Independent replay of new continuous root evidence, scoped task labels only."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
from itertools import product
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,generate,verify_path,digest
from rampd_core.datasets.split_manifest import canonical_digest
from probe_continuous_resource_bridge import resource_scenarios
from probe_rolling_curve_planner import candidates


def run(source,out):
    s=json.loads((source/'summary.json').read_text());p=source/'path_evidence.jsonl'
    if s['scope']!='DECLARED_MULTI_RESOURCE_CONTINUOUS_ROLLING_NOT_GENERAL_SC' or hashlib.sha256(p.read_bytes()).hexdigest()!=s['hashes'][p.name]:raise ValueError('receipt')
    data=list(map(json.loads,p.read_text().splitlines()));by={};counts=Counter();task_rows=[];rows=[];seen=set();out.mkdir(parents=True,exist_ok=False)
    for fam,receipt,W in resource_scenarios(s['tasks']):
        bank=candidates(tuple(W));table={};certs={p:generate(INITIAL,p) for p in bank};src={(r['world'],tuple(tuple(u) for u in r['path'])):r for r in data if r['family']==fam and r['receipt']==receipt}
        if len(src)!=len(W)*len(bank) or set(src)!={(w,p) for w in W for p in bank}:raise ValueError('root candidate roster')
        for w,path in src:
            r=src[w,path];z=verify_path(INITIAL,certs[path],path,w,terminal=True,world_override=W[w]);v='PASS' if z['ok'] else 'FAIL' if z['endpoint_collision_proved'] else 'UNKNOWN';win=all(a['window_ok'] for slab in z['rows'] for a in slab['resources']);cap=all(a['capacity_ok'] for slab in z['rows'] for a in slab['resources'])
            components=dict(road=min(x['road_lower'] for x in z['rows']),collision=min(x['collision_lower'] for x in z['rows']),friction=1-max(x['friction_upper'] for x in z['rows'])) if v=='PASS' else None
            if r['component_lower']!=components or v!=r['verdict'] or canonical_digest(r['world_definition'])!=canonical_digest(W[w]) or r['initial']!=INITIAL or set(r['allowed_support'])!=set(W):raise ValueError('root evidence mismatch')
            c=dict(family=fam,receipt=receipt,world=w,inputs=dict(complete_hypotheses=W,initial=INITIAL,path=path),targets=dict(candidate_world_verdict=v,resource_possible_occupancy_outer=z['possible_resource_intervals'],resource_window_verdict='PASS' if win else 'UNKNOWN',capacity_verdict='PASS' if cap else 'UNKNOWN',candidate_component_lower=components),scope='DECLARED_CONTINUOUS_ROOT_CANDIDATE_NOT_TASK_SC',training_allowed=False,online_allowed=False,formal_sc=False);c['digest']=canonical_digest(c);rows.append(c);counts['candidate_'+v]+=1;counts['window_'+('PASS' if win else 'UNKNOWN')]+=1;table[w,path]=v
        policies=[]
        for ps in product(bank,repeat=len(W)):
            if any(p[:receipt]!=ps[0][:receipt] for p in ps):continue
            verdicts=[table[w,p] for w,p in zip(W,ps)];v='FAIL' if 'FAIL' in verdicts else 'PASS' if all(x=='PASS' for x in verdicts) else 'UNKNOWN';policies.append(v);counts['policy_'+v]+=1
        v='PASS' if 'PASS' in policies else 'FAIL' if policies and all(x=='FAIL' for x in policies) else 'UNKNOWN';counts['task_'+v]+=1
        tr=dict(family=fam,receipt=receipt,inputs=dict(worlds=W,initial=INITIAL,finite_control_bank=bank),targets=dict(finite_task_viability=1 if v=='PASS' else 0 if v=='FAIL' else None,task_verdict=v,policy_count=len(policies),general_deferral=None,task_optimal_margin=None),scope='FINITE_ROOT_POLICY_CLASS_ONLY',training_allowed=False,online_allowed=False,formal_sc=False);tr['digest']=canonical_digest(tr);task_rows.append(tr)
    if len(rows)!=len(data):raise ValueError('duplicate evidence rows')
    for name,rr in [('candidate_world',rows),('task',task_rows)]:
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rr))
    report=dict(scope='REPLAYED_DECLARED_MULTI_RESOURCE_CONTINUOUS_TEACHER',counts=dict(counts),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.jsonl')},general_deferral=0,full_sc=0,training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
