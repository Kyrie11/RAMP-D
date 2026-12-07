#!/usr/bin/env python3
"""One family-held-out diagnostic from a complete logged V2 reference table.
No Native re-integration, no online gradient updates, no general SC labels.
"""
import argparse,json,sys,random
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from audit_dynamic_online_value import run as audit
from probe_multistage_search_value import nominal_penalty
from rampd_core.learning.sc_work_pilot import features,fit,WorkRanker,TARGETS
from rampd_core.learning.finite_discovery_audit import exclusion_targets
from rampd_core.learning.multistage_search_value import budget_selector,minimum_bundle
from rampd_core.datasets.factual_dataset import file_sha

def path(p):return tuple(tuple(u) for u in p)
def case(r):
    t=r['task'];ws=tuple(t['worlds']);bank=tuple(map(path,r['bank']));v={(z['world'],path(z['path'])):z['status'] for z in r['reference_records']};return t,ws,bank,v

def samples(r):
    t,ws,bank,v=case(r);cells=[(w,p) for p in bank for w in ws];cheap=lambda w,p:nominal_penalty(t,w,p);rows=[]
    for seed in range(3):
        order=cells[:];random.Random(seed).shuffle(order)
        for k in (0,4,8,12,16):
            seen=order[:k];obs=tuple((w,p,v[w,p]) for w,p in seen);rem=tuple(c for c in cells if c not in seen)
            for z in exclusion_targets(t,ws,bank,v,seen):
                c=(z['world'],z['path']);d=z['optimistic_before'];rows.append(dict(family=r['family'],x=features(t,ws,c,rem,obs,cheap),y=[z['discovery_progress'],z['physical_fail_witness_retired']/d if d else 0.,z['unknown_retired']/d if d else 0.]))
    return rows

def replay(r,model,budget):
    t,ws,bank,v=case(r);cheap=lambda w,p:nominal_penalty(t,w,p);rem=[(w,p) for p in bank for w in ws];obs=[];sel=budget_selector(t,ws,{c:cheap(*c) for c in rem}) if model is None else WorkRanker(t,ws,cheap,model);found=False
    while rem and len(obs)+1+len(ws)<=budget:
        passed={(w,p):0. for w,p,s in obs if s=='PASS'};optimistic=passed|{c:1. for c in rem};b=minimum_bundle(t,ws,optimistic)
        if b is None or len(obs)+b[0]+len(ws)>budget:break
        c=sel(tuple(rem),tuple(obs));rem.remove(c);obs.append((*c,v[c]));found=minimum_bundle(t,ws,{(w,p):0. for w,p,s in obs if s=='PASS'}) is not None
        if found:break
    return dict(bundle_found=found,checks=len(obs)+(len(ws) if found else 0),order=[(w,p,s) for w,p,s in obs])

def run(source,out,heldout):
    audit(source);raw=json.loads((source/'families.json').read_text());names={r['family'] for r in raw}
    if heldout not in names or len(names)!=len(raw) or len(names)<3:raise ValueError('independent family roster')
    tr=[z for r in raw if r['family']!=heldout for z in samples(r)];va=[z for r in raw if r['family']==heldout for z in samples(r)];model=fit(tr);model.update(train_families=sorted(names-{heldout}),heldout_family=heldout,source_sha256=file_sha(source/'families.json'))
    out.mkdir(parents=True,exist_ok=False);(out/'model.json').write_text(json.dumps(model,indent=2,allow_nan=False));(out/'teacher.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in tr+va));held=next(r for r in raw if r['family']==heldout)
    report=dict(scope='HELDOUT_FINITE_TABLE_REPLAY_NOT_NATIVE_OR_GENERALIZATION',train_rows=len(tr),validation_rows=len(va),model_sha256=file_sha(out/'model.json'),teacher_sha256=file_sha(out/'teacher.jsonl'),heldout_family=heldout,train_families=model['train_families'],target_denominators=dict(zip(TARGETS,model['denominators'])),results={str(b):{k:replay(held,m,b) for k,m in [('cheap',None),('sc_work',model)]} for b in (8,12,24)},formal_sc=False,production_training_allowed=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--heldout',default='slow');a=p.parse_args();print(run(a.source,a.output,a.heldout))
