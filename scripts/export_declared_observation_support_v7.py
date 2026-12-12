#!/usr/bin/env python3
"""Exact finite observation-history support on a fixed stationary prefix.
Reuse V6 closure profiles and existing local observation relation. The support
is COMPLETE ONLY for these declared hypotheses, not real sensor uncertainty or
an assertion of policy-relevant option disjointness.
"""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.incident_scenarios import CLOCK_PROFILES
from rampd_core.datasets.incident_response import Closure,observed_public,observation_contract

def separation(histories_a,histories_b,times):
    if not histories_a or not histories_b or not times or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('support clock')
    if any(len(h)!=len(times) for h in histories_a+histories_b):raise ValueError('history coverage')
    for k,t in enumerate(times):
        a={tuple(h[:k+1]) for h in histories_a};b={tuple(h[:k+1]) for h in histories_b}
        if a.isdisjoint(b):return dict(lower_s=str(t),upper_s=str(t),common_trace_through_s=None if k==0 else str(times[k-1]),status='EXACT_FINITE_DECLARED_DISJOINT_PREFIX_SUPPORT')
    return dict(lower_s=str(times[-1]),upper_s=None,common_trace_through_s=str(times[-1]),status='COMMON_HISTORY_THROUGH_WINDOW_NO_FINITE_UPPER_PROVED')

def build(specs,position,*,steps=60):
    if set(specs)!=set(CLOCK_PROFILES):raise ValueError('full existing clock roster')
    times=[Q(i,10) for i in range(steps+1)];a=[];b=[];worlds=[]
    for name,s in sorted(specs.items()):
        c=Closure(**s['closure']);c.validate();o=observation_contract(s);eid=s['ego_id'];actor=[position,0.,next(x['length'] for x in s['vehicles'] if x['id']==eid)]
        if not 0<=position-actor[2]/2<position+actor[2]/2<c.start:raise ValueError('staging outside resource')
        for event,group in ((True,a),(False,b)):
            hs=[observed_public(c,s['receipts'][eid],actor,t,event,o) for t in times];group.append([json.dumps(x,sort_keys=True) for x in hs]);worlds.append(dict(profile=name,event=event,history=hs))
    z=separation(a,b,times)
    # Pairwise max == cross-class disjoint support time in this complete finite model.
    pairs=[separation([x],[y],times) for x in a for y in b];upp=[x['upper_s'] for x in pairs]
    if z['upper_s']!=(None if None in upp else str(max(map(Q,upp)))):raise ValueError('pair/union separation mismatch')
    return dict(position_m=position,stationary_prefix=dict(speed_mps=0.,acceleration_mps2=0.,duration_s=str(times[-1])),times_s=list(map(str,times)),worlds=worlds,separation=z,decision_relevance_proved=False,physical_prefix_certified=False,general_Tobs_plus=None,training_allowed=False,online_allowed=False,formal_sc=False)

def run(source,out):
    source,out=map(Path,(source,out));s=json.loads((source/'summary.json').read_text());p=source/'rows.jsonl';h=file_sha(p)
    if h!=s['files'][p.name] or s['training_allowed'] is not False:raise ValueError('source binding')
    groups={};counts=Counter();rows=[]
    for r in map(json.loads,p.open()):
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('source digest')
        spec=r['pair']['spec'];key=(spec['split'],spec['family_id']);g=groups.setdefault(key,{})
        if r['profile'] in g:raise ValueError('duplicate profile')
        g[r['profile']]=spec
    for (split,family),specs in groups.items():
        if set(specs)!=set(CLOCK_PROFILES):raise ValueError('profile roster')
        geom={(x['closure']['start'],x['closure']['end'],x['observation_model']['range_m']) for x in specs.values()}
        if len(geom)!=1:raise ValueError('geometry varies by hidden clock')
        start,end,cue=geom.pop();length=next(x['length'] for x in next(iter(specs.values()))['vehicles'] if x['id']==next(iter(specs.values()))['ego_id'])
        for name,position in [('within_declared_cue',start-length/2-cue/2),('outside_declared_cue',start-length/2-cue-2)]:
            r=dict(split=split,family=family,condition=name,source_sha256=h,**build(specs,position));r['digest']=canonical_digest(r);rows.append(r);counts[split+':'+name+':'+r['separation']['status']]+=1
    if file_sha(p)!=h:raise ValueError('source changed')
    out.mkdir(parents=True,exist_ok=False);dest=out/'rows.jsonl';dest.write_text(''.join(json.dumps(r)+'\n' for r in rows));res=dict(scope='EXACT_FINITE_DECLARED_OBSERVATION_MODEL_STATIONARY_PREFIX_NOT_GENERAL_ICG',counts=dict(counts),rows=len(rows),source_sha256=h,files={dest.name:file_sha(dest)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
