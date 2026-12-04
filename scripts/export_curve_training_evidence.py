#!/usr/bin/env python3
"""Replay root candidate paths and derive multiple scoped targets from one table."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,generate,verify_path,digest
from rampd_core.rolling_curve_planner import margins
from rampd_core.learning.curve_supervision import aggregate_prefix_grid
from probe_native_lazy_policy_search import scenarios
from probe_rolling_curve_planner import candidates

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(source,out):
    s=json.loads((source/'summary.json').read_text());p=source/'path_evidence.jsonl'
    if s['scope']!='DECLARED_CONTINUOUS_NUMERICAL_ROLLING_NOT_GENERAL_SC' or any(sha(source/k)!=v for k,v in s['hashes'].items()):raise ValueError('source binding')
    by={}
    for r in map(json.loads,p.read_text().splitlines()):
        if r['time']!=0:continue
        key=(r['family'],r['receipt'],r['world'],tuple(map(tuple,r['path'])))
        if key in by and by[key]!=r:raise ValueError('inconsistent duplicate')
        by[key]=r
    tasks=list(scenarios(s['tasks']));expected={(f,t,w,p) for f,t,ws in tasks for w in ws for p in candidates(tuple(ws))}
    if set(by)!=expected:raise ValueError('incomplete root roster')
    cache={};rows=[];groups=[];policies=[]
    for f,t,ws in tasks:
        ps=candidates(tuple(ws));table={}
        for w in ws:
            for path in ps:
                r=by[f,t,w,path]
                if r['initial']!=INITIAL or digest(r['world_definition'])!=digest(ws[w]) or set(r['allowed_support'])!=set(ws):raise ValueError('root context')
                if path not in cache:cache[path]=generate(INITIAL,path)
                z=verify_path(INITIAL,cache[path],path,w,Q(0),True,world_override=ws[w]);v='PASS' if z['ok'] else 'FAIL' if z['endpoint_collision_proved'] else 'UNKNOWN'
                comp={k:val for k,val in [('road',min(q['road_lower'] for q in z['rows'])),('collision',min(q['collision_lower'] for q in z['rows'])),('friction',1-max(q['friction_upper'] for q in z['rows']))]} if v=='PASS' else None
                m=margins(z) if v=='PASS' else None
                if v!=r['verdict'] or m is not None and abs(m-r['margin'])>1e-10 or comp!=r['component_lower']:raise ValueError('replay mismatch')
                table[w,path]=dict(verdict=v,margin=m)
                row=dict(family=f,receipt=t,world=w,inputs=dict(hypothesis=ws[w],candidate=path,initial=INITIAL),targets=dict(candidate_path_verdict=v,certified_component_lower=comp,certificate_proxy=m),replay_digest=digest(z),scope='DECLARED_HYPOTHESIS_CANDIDATE_ONLY',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=digest(row);rows.append(row)
        q=aggregate_prefix_grid(ws,ps,table,t);pp=q.pop('policies')
        for r in pp:
            r.update(family=f,receipt=t,scope='DECLARED_FINITE_PUBLIC_POLICY_CERTIFICATE_PROXY',training_allowed=False,formal_sc=False);r['digest']=digest(r);policies.append(r)
        q.update(family=f,receipt=t,inputs=dict(worlds=ws,candidates=ps,initial=INITIAL),general_deferral=None,training_allowed=False,formal_sc=False);q['digest']=digest(q);groups.append(q)
    out.mkdir(parents=True,exist_ok=False)
    for name,data in [('candidate_world',rows),('public_policy',policies),('prefix_grid',groups)]:
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in data))
    summary=dict(scope='REPLAYED_FINITE_CONTINUOUS_TRAINING_EVIDENCE',source_sha256=sha(p),candidate_world=dict(Counter(r['targets']['candidate_path_verdict'] for r in rows)),public_policy=dict(Counter(r['verdict'] for r in policies)),prefix_grid=dict(Counter(g['verdict'] for r in groups for g in r['grid'])),root_viability=dict(Counter(str(r['root_viability']) for r in groups)),known_prefix_bounds=sum(r['lower'] is not None for r in groups),exact_prefix_bounds=sum(r['lower'] is not None and r['lower']==r['upper'] for r in groups),general_deferral_labels=0,formal_sc=False,training_allowed=False,online_allowed=False,hashes={p.name:sha(p) for p in out.glob('*.jsonl')});(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
