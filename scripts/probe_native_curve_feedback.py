#!/usr/bin/env python3
"""Learn candidate-world warm-start ranking from replayed Native paths.
Tiny declared family split; full lexicographic optimizer remains separate.
"""
import argparse,hashlib,itertools,json,math,statistics,sys,time
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.curved_branch_reference import generate,verify_path,INITIAL
from rampd_core.rolling_curve_planner import margins
from probe_native_lazy_policy_search import scenarios,nominal_endpoint
from probe_rolling_curve_planner import candidates


def features(w,p):
    x,y=w['obstacle'];vel=w.get('obstacle_velocity',[[0.,0.],[0.,0.]])
    return [*map(lambda z:z/12,x),*map(lambda z:z/3,y),*sum(vel,[]),float(Q(w['opens']))]+[u[1]*10 for u in p]

def verdict(r):return 'PASS' if r['ok'] else 'FAIL' if r['endpoint_collision_proved'] else 'UNKNOWN'

def run(a):
    torch.set_num_threads(1);s=json.loads((a.source/'summary.json').read_text());p=a.source/'path_evidence.jsonl'
    if s['scope']!='DECLARED_CONTINUOUS_NUMERICAL_ROLLING_NOT_GENERAL_SC' or any(hashlib.sha256((a.source/name).read_bytes()).hexdigest()!=s['hashes'][name] for name in ('path_evidence.jsonl','roots.jsonl')):raise ValueError('evidence binding')
    declared={(fam,receipt):worlds for fam,receipt,worlds in scenarios(s['tasks'])}
    by={};all_rows=[]
    for line in p.read_text().splitlines():
        r=json.loads(line);all_rows.append(r)
        if r['time']!=0:continue
        key=(r['family'],r['receipt'],r['world'],tuple(map(tuple,r['path'])))
        if key in by and by[key]!=r:raise ValueError('duplicate inconsistent label')
        by[key]=r
    # Rebuild and replay all unique root candidate-world cells. Never use an
    # unverified label as a known negative. Hold families, not repeated rows.
    train=[];val=[];cache={};t0=time.perf_counter();families=sorted({k[0] for k in by});cut=len(families)//2
    if cut<2:raise ValueError('need >=4 family groups')
    expected={(fam,receipt,w,tuple(p)) for (fam,receipt),worlds in declared.items() for w in worlds for p in candidates(tuple(worlds))}
    if set(by)!=expected:raise ValueError('root candidate roster')
    for (fam,receipt,w,path),r in by.items():
        if r['initial']!=INITIAL or r['world_definition']!=json.loads(json.dumps(declared[fam,receipt][w])) or set(r['allowed_support'])!=set(declared[fam,receipt]):raise ValueError('root context')
        if path not in cache:cache[path]=generate(INITIAL,path)
        z=verify_path(INITIAL,cache[path],path,w,Q(0),True,world_override=r['world_definition'])
        if verdict(z)!=r['verdict'] or z['ok'] and abs(margins(z)-r['margin'])>1e-10:raise ValueError('root replay mismatch')
        if r['verdict']!='UNKNOWN':(train if fam in families[:cut] else val).append((features(r['world_definition'],path),float(r['verdict']=='FAIL')))
    X=torch.tensor([x for x,y in train]);Y=torch.tensor([y for x,y in train]);replay_s=time.perf_counter()-t0
    tasks=[(fam,rec,w) for fam,rec,w in scenarios(s['tasks']) if fam in families[cut:]];roots={(r['family'],r['receipt']):r for r in map(json.loads,(a.source/'roots.jsonl').read_text().splitlines())}
    def evaluate(kind,model=None):
        reports=[]
        for fam,receipt,worlds in tasks:
            ids=tuple(worlds);paths=candidates(ids);policies=[ps for ps in itertools.product(paths,repeat=len(ids)) if all(p[:receipt]==ps[0][:receipt] for p in ps)]
            def score(w,p):
                if kind=='fixed':return 0.
                if kind=='learned':
                    with torch.no_grad():return float(model(torch.tensor(features(worlds[w],p))).sigmoid().item())
                x,y,h=nominal_endpoint(list(p[1:]));corner=(x+3*math.cos(h)-(1 if w=='lower' else -1)*math.sin(h),y+3*math.sin(h)+(1 if w=='lower' else -1)*math.cos(h));ob=worlds[w]['obstacle'];sep=max(max(lo-c,c-hi) for c,(lo,hi) in zip(corner,ob));return -sep
            policies.sort(key=lambda ps:max(score(w,p) for w,p in zip(ids,ps)))
            cells={};gen={};checks=0;accepted=None;ts=time.perf_counter()
            for ps in policies:
                passed=True
                for w,p in sorted(zip(ids,ps),key=lambda z:-score(*z)):
                    if (w,p) not in cells:
                        if p not in gen:gen[p]=generate(INITIAL,p)
                        cells[w,p]=verify_path(INITIAL,gen[p],p,w,Q(0),True,world_override=worlds[w]);checks+=1
                    if not cells[w,p]['ok']:passed=False;break
                if passed:accepted=ps;break
            if bool(accepted)!=(roots[fam,receipt]['status']=='CERTIFIED_RESTRICTED_SUFFIX'):raise AssertionError('warm start/full reference mismatch')
            reports.append(dict(family=fam,receipt=receipt,accepted=accepted is not None,native_checks=checks,elapsed_s=time.perf_counter()-ts))
        return dict(kind=kind,mean_native_checks=statistics.mean(r['native_checks'] for r in reports),mean_elapsed_s=statistics.mean(r['elapsed_s'] for r in reports),agreement=len(reports),rows=reports)
    results=[evaluate('fixed'),evaluate('structural')]
    for seed in (7,17,27):
        torch.manual_seed(seed);m=nn.Sequential(nn.Linear(X.shape[1],16),nn.SiLU(),nn.Linear(16,1));o=torch.optim.AdamW(m.parameters(),lr=.01)
        for _ in range(a.epochs):
            loss=nn.functional.binary_cross_entropy_with_logits(m(X).flatten(),Y);o.zero_grad();loss.backward();o.step()
        results.append(dict(seed=seed,**evaluate('learned',m)))
    out=dict(scope='NATIVE_DECLARED_WARM_START_NOT_LEX_OPTIMIZER_OR_REAL_REA',replayed_root_rows=len(by),replay_s=replay_s,train_families=families[:cut],validation_families=families[cut:],known_training=len(train),known_validation=len(val),unknown_root_rows=len(by)-len(train)-len(val),results=results,formal_sc=False,training_allowed=False,online_allowed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print([(r['kind'],r['mean_native_checks'],r['agreement']) for r in results])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=30);run(p.parse_args())
