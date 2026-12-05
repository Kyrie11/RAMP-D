#!/usr/bin/env python3
"""Independent proof and execution replay of prediction-guided declared policies."""
import argparse,json,hashlib,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,verify_path,box,digest
from rampd_core.rolling_curve_planner import context_identity,public_support,select_verified
from probe_continuous_resource_bridge import resource_scenarios
from probe_rolling_curve_planner import candidates
from replay_curved_execution import plant

def run(source,out):
 s=json.loads((source/'summary.json').read_text());files={p.name:p for p in source.glob('*.jsonl')}
 if s['scope']!='REAL_CHECKPOINT_DECLARED_HYPOTHESIS_NUMERIC_PLANNER_NOT_REAL_SENSOR_OR_SC' or set(files)!=set(s['hashes']) or any(hashlib.sha256(files[k].read_bytes()).hexdigest()!=v for k,v in s['hashes'].items()):raise ValueError('receipt identity')
 defs={(f,t):w for f,t,w in resource_scenarios()};modes=('fixed','cheap','A','B','C','D') if 'cheap' in s['root_metrics'] else ('fixed','A','B','C','D');roots={};root_replays=0;cycles=checks=full=inherit=0;seen=set();hist={}
 for r in map(json.loads,files['roots.jsonl'].open()):
    k=(r['family'],r['receipt'],r['mode']);W=defs[k[:2]]
    if k in roots or k[2] not in modes or r['checks']>s['budget']:raise ValueError('root roster/budget')
    roots[k]=r;pol=r['policy']
    if pol is None:
        if r['status']!='UNKNOWN':raise ValueError('missing policy')
        continue
    if r['status']!='CERTIFIED_RESTRICTED_SUFFIX' or set(pol)!=set(W) or digest(pol)!=r['context']:raise ValueError('policy identity')
    ps=[z['path'] for z in pol.values()];expected=[]
    if any(p[:k[1]]!=ps[0][:k[1]] for p in ps):raise ValueError('nonanticipative root')
    for w in W:
        p=pol[w];z=verify_path(INITIAL,p['certificates'],p['path'],w,terminal=True,world_override=W[w]);root_replays+=1
        if not z['ok']:raise ValueError('root verification')
        expected.append(digest(z))
    if expected!=r['replay']:raise ValueError('root replay digest')
 if set(roots)!={(*k,m) for k in defs for m in modes} or len(roots)!=s['roots']:raise ValueError('incomplete roots')
 for key,W in defs.items():
    ref=select_verified(INITIAL,W,tuple(W),0,key[1],candidates(tuple(W)))
    if any(roots[(*key,m)]['reference']!=ref['status'] or roots[(*key,m)]['reference_best_margin']!=ref.get('best_certified_margin') for m in modes):raise ValueError('full reference mismatch')
 for e in map(json.loads,files['episodes.jsonl'].open()):
    key=(e['family'],e['receipt']);W=defs[key];true=e['world'];m=e['mode'];rid=(*key,m,true)
    if rid in seen or true not in W or m not in modes[1:] or not e['accepted'] or len(e['trace'])!=4:raise ValueError('episode roster')
    seen.add(rid);B=tuple(W);state=INITIAL;history=();point=[0.,0.,0.,2.,0.,0.];prior=None
    for k,r in enumerate(e['trace']):
        cert=r['certificate'];u=r['control'];pol=r['policy'];ps=[z['path'] for z in pol.values()];common=max(0,key[1]-k);h=(*key,m,history);sig=(u,cert['initial'],cert['endpoint'])
        if h in hist and hist[h]!=sig:raise ValueError('public history control mismatch')
        hist[h]=sig
        if r['time']!=k or tuple(r['support'])!=B or r['context']!=context_identity(W,key[1]) or cert['initial']!=state or digest(pol)!=r['policy_digest'] or set(pol)!=set(B) or any(len(p['path'])!=4-k or len(p['certificates'])!=4-k or p['path'][0]!=u or p['certificates'][0]!=cert or p['path'][:common]!=ps[0][:common] for p in pol.values()):raise ValueError('policy/clock binding')
        if r['authorization']=='INHERITED_RESTRICTED_SUFFIX':
            if pol!=prior or r['native_path_checks']!=0:raise ValueError('inheritance mismatch')
            inherit+=1
        elif r['authorization']=='CERTIFIED_RESTRICTED_SUFFIX':
            expected=[]
            for w in B:
                p=pol[w];z=verify_path(state,p['certificates'],p['path'],w,Q(k),True,world_override=W[w]);full+=1
                if not z['ok']:raise ValueError('suffix verification')
                expected.append(digest(z))
            if expected!=r['replay']:raise ValueError('suffix digest')
        else:raise ValueError('authorization')
        for w in B:
            z=verify_path(state,[cert],[u],w,Q(k),k==3,world_override=W[w]);checks+=1
            if not z['ok']:raise ValueError('executed control verification')
        point,_=plant(point,u,(0.,0.),cert)
        if len(r['endpoint'])!=6 or any(abs(a-b)>1e-10 for a,b in zip(point,r['endpoint'])):raise ValueError('plant replay')
        obs='SILENCE' if k+1<key[1] else true
        if obs!=r['observation']:raise ValueError('observation mismatch')
        B=public_support(W,key[1],k+1,obs,B);history+=(obs,);state=cert['endpoint'];prior={w:dict(path=pol[w]['path'][1:],certificates=pol[w]['certificates'][1:]) for w in B};post=r['post']
        if tuple(post['support'])!=B or post['time']!=k+1 or post['remaining_rank']!=3-k or post['done']!=(k==3):raise ValueError('posterior/rank')
        cycles+=1
 expected=set() if s['root_only'] else {('resource_curve_1',1,m,w) for m in ('A','B','C','D') for w in defs[('resource_curve_1',1)]}
 if seen!=expected or cycles!=s['cycles'] or len(seen)!=s['episodes']:raise ValueError('episode coverage')
 report=dict(scope='REPLAYED_DECLARED_PREDICTION_GUIDED_AUTHORIZATION',root_rows=len(roots),root_world_replays=root_replays,episodes=len(seen),cycles=cycles,world_slab_checks=checks,full_suffix_replays=full,exact_inheritance=inherit,public_history_cells=len(hist),source_hashes=s['hashes'],formal_sc=False,online_allowed=False,training_allowed=False);out.write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
