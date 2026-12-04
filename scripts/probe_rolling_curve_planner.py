#!/usr/bin/env python3
"""Numerical closed-loop declared two-world fixture. No simulator authorization."""
import argparse,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.rolling_curve_planner import RollingCurve,select_verified
from rampd_core.curved_branch_reference import INITIAL,PREFIX,digest
from probe_native_lazy_policy_search import scenarios,family,nominal_endpoint
from replay_curved_execution import plant

def candidates(support):
    from scipy.optimize import minimize_scalar
    out=[tuple([PREFIX]+v) for v in family().values()]
    for w in support:
        target=0.38 if w=='upper' else -0.38
        def obj(x):
            px,py,psi=nominal_endpoint([(0.,x),(0.,-x),(0.,0.)]);return (py-target)**2+.05*psi**2+.001*x*x
        z=minimize_scalar(obj,bounds=(-.095,.095),method='bounded',options={'xatol':1e-5})
        if z.success:out.append(tuple([PREFIX,(0.,float(z.x)),(0.,-float(z.x)),(0.,0.)]))
    return list(dict.fromkeys(out))

def run(a):
    if not 2<=a.tasks<=32:raise ValueError('bounded tasks')
    a.output.mkdir(parents=True,exist_ok=False);episodes=[];roots=[];cells=[];t0=time.perf_counter()
    for fam,receipt,worlds in scenarios(a.tasks):
        bank=candidates(tuple(worlds));root=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank);rev=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,list(reversed(bank)),priority=tuple(reversed(worlds)))
        assert root['status']==rev['status']
        if root['policy'] is not None:assert abs(root['margin']-rev['margin'])<1e-12 and abs(root['cost']-rev['cost'])<1e-12
        roots.append(dict(family=fam,receipt=receipt,status=root['status'],margin=root.get('margin'),cost=root.get('cost'),calls=root['calls'],candidate_count=len(bank),reverse_agreement=True))
        for r in root['records']:cells.append(dict(family=fam,receipt=receipt,time=0,scope='DECLARED_NATIVE_PATH',**r))
        if root['policy'] is None:continue
        for true in worlds:
            x=[0.,0.,0.,2.,0.,0.];engine=RollingCurve(worlds,receipt,x);trace=[]
            while engine.time<4:
                k=engine.time;allowed=engine.support;paths=[p[k:] for p in candidates(allowed)]
                r=engine.plan(paths,priority=tuple(reversed(allowed)),max_checks=0 if k==2 else None)
                if r['policy'] is None:raise AssertionError('inherited valid suffix lost')
                x,points=plant(x,r['control'],(0.,0.),r['certificate']);obs='SILENCE' if k+1<receipt else true
                post=engine.observe(k+1,x,obs);trace.append(dict(time=k,authorization=r['status'],support=allowed,control=r['control'],certified_margin=r['margin'],candidate_cost=r['cost'],native_path_checks=r['calls'],context=r['context'],certificate=r['certificate'],policy=r['policy'],policy_digest=digest(r['policy']),integration_calls=r.get('integration_calls',0),replay=r['replay'],observation=obs,post=post,endpoint=x))
                for c in r['records']:cells.append(dict(family=fam,receipt=receipt,time=k,scope='DECLARED_NATIVE_PATH',**c))
            episodes.append(dict(family=fam,receipt=receipt,world=true,trace=trace,accepted=True))
    for name,data in [('roots',roots),('episodes',episodes),('path_evidence',cells)]:
        (a.output/(name+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in data))
    report=dict(scope='DECLARED_CONTINUOUS_NUMERICAL_ROLLING_NOT_GENERAL_SC',execution_schema='rampd.rolling_execution.v2',tasks=len(roots),verified=sum(r['status'].startswith('CERTIFIED') for r in roots),unknown=sum(r['status']=='UNKNOWN' for r in roots),episodes=len(episodes),cycles=sum(len(e['trace']) for e in episodes),inherited_cycles=sum(t['authorization']=='INHERITED_RESTRICTED_SUFFIX' for e in episodes for t in e['trace']),path_evidence=len(cells),verdict_counts={v:sum(c['verdict']==v for c in cells) for v in ('PASS','FAIL','UNKNOWN')},elapsed_s=time.perf_counter()-t0,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.glob('*.jsonl')},formal_sc=False,online_allowed=False,training_allowed=False)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=int,default=8);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
