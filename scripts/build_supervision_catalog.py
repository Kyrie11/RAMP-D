#!/usr/bin/env python3
"""Bind scoped evidence to source receipts; never promote to training authority."""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
OBJECTIVES=('joint','event','occupancy','observation','viability','margin','deadline','causal')

def register(d,kind):
    s=json.loads((d/'summary.json').read_text())
    if s.get('training_allowed') is not False or s.get('formal_sc') is not False:raise ValueError('review scope required')
    if kind=='sumo':
        p=d/'pair_evidence.jsonl';expected=s['labels_sha256'];schema='rampd.sumo_pair_evidence.v1'
        targets={'joint':'simulator sampled longitudinal trajectory','occupancy':'declared lane interval sampled proxy','causal':'paired ego release intervention in simulator'}
    elif kind=='temporal':
        p=d/'cell_evidence.jsonl';expected=s['output_sha256'];schema='rampd.finite_cell_evidence.v1'
        targets={'viability':'complete declared finite safe-wait/route class','deadline':'latest feasible forced-wait event-grid point, not general deferral'}
    else:raise ValueError('unsupported source')
    if file_sha(p)!=expected:raise ValueError('file digest mismatch')
    counts=Counter();seen=set();families={}
    with p.open() as f:
        for line in f:
            r=json.loads(line);digest=r.pop('digest')
            if r['schema']!=schema or canonical_digest(r)!=digest or digest in seen or r.get('training_allowed') is not False or r.get('formal_sc') is not False:raise ValueError('row identity or scope')
            seen.add(digest);counts['rows']+=1
            if kind=='sumo':
                mask=r['evidence_available']
                if set(mask)!=set(OBJECTIVES) or set(k for k,v in mask.items() if v)!=set(targets):raise ValueError('unexpected availability')
                for k,v in mask.items():counts[k]+=bool(v)
            else:
                t=r['targets'];sp=r['split'];family=r['family']
                if sp not in ('training','validation') or families.setdefault(family,sp)!=sp or canonical_digest(r['inputs']['source'])!=r['source_digest']:raise ValueError('family provenance')
                if t['viability'] not in (0,1) or t['physical_margin'] is not None or t['general_deferral'] is not None:raise ValueError('invalid finite target')
                counts['viability']+=1;counts['deadline']+=t['latest_forced_wait_grid_point'] is not None;counts['critical_role_queries']+=len(t['critical_roles']['minimal_blocking_coalitions']);counts[sp+'_rows']+=1
    if not counts['rows']:raise ValueError('empty evidence')
    return dict(kind=kind,summary_sha256=file_sha(d/'summary.json'),rows_sha256=expected,counts=dict(counts),families=len(families),available_scoped_targets=targets,training_allowed=False,formal_sc=False)

def register_native(source,audit_path):
    s=json.loads((source/'summary.json').read_text());r=json.loads(audit_path.read_text());p=source/'policy_evidence.jsonl'
    if r.get('status')!='REPLAYED_FIXED_CLASS_NATIVE_EVIDENCE_NOT_GENERAL_SC_OR_TRAINING_AUTHORIZATION' or r.get('training_allowed') is not False or r.get('formal_sc') is not False or file_sha(p)!=s['policy_evidence_sha256'] or file_sha(p)!=r['policy_evidence_sha256'] or file_sha(source/'certificates.json')!=r['certificate_sha256']:raise ValueError('Native evidence audit binding')
    seen=set();counts=Counter();families=set();task_labels={}
    for line in p.read_text().splitlines():
        x=json.loads(line);key=x['family'],x['receipt'],x['policy_id'];task=key[:2]
        if key in seen or x.get('scope')!='FIXED_PREFIX_COMPLETE_FINITE_TAIL_CLASS' or x.get('training_allowed') is not False or x.get('formal_sc') is not False or x.get('general_deferral') is not None or x['certificate_sha256']!=r['certificate_sha256']:raise ValueError('Native row scope')
        seen.add(key);families.add(key[0]);counts['rows']+=1;v=x['candidate_verdict'];y=x['candidate_viability']
        if y!=(1 if v=='PASS' else 0 if v=='FAIL' else None) or v not in ('PASS','FAIL','UNKNOWN') or task_labels.setdefault(task,x['task_viability'])!=x['task_viability']:raise ValueError('Native label semantics')
        m=x.get('margin_component_lower')
        if v=='PASS' and (not isinstance(m,dict) or set(m)!={'road','collision','friction'} or any(not isinstance(z,(int,float)) or isinstance(z,bool) or not math.isfinite(z) for z in m.values()) or m['road']<0 or m['collision']<=0 or m['friction']<0):raise ValueError('Native PASS margin semantics')
        if v!='PASS' and m is not None:raise ValueError('unverified margin')
        counts['viability']+=y is not None;counts['margin']+=v=='PASS';counts['observation_clock']+=x['observation_clock'] is not None;counts['general_deferral']+=0;counts['deadline']+=0;counts['candidate_'+v]+=1
    if counts['rows']!=r['policy_rows'] or {k:counts['candidate_'+k] for k in ('PASS','FAIL','UNKNOWN')}!={k:r['candidate_verdicts'].get(k,0) for k in ('PASS','FAIL','UNKNOWN')}:raise ValueError('Native counts')
    return dict(kind='native_fixed_class',summary_sha256=file_sha(source/'summary.json'),rows_sha256=file_sha(p),audit_sha256=file_sha(audit_path),families=len(families),counts=dict(counts,task_labels_known=sum(v is not None for v in task_labels.values())),available_scoped_targets={'viability':'candidate-level finite public policy verdict; task label separately scoped','margin':'certified per-component lower bounds, PASS only','deadline':'general deferral unavailable; observation_clock separate deterministic evidence'},training_allowed=False,formal_sc=False)

def main(a):
    sources=[register(d,'sumo') for d in a.sumo]+[register(d,'temporal') for d in a.temporal]+([register_native(*a.native)] if getattr(a,'native',None) else [])
    if not sources or len({x['rows_sha256'] for x in sources})!=len(sources):raise ValueError('no sources or duplicate source')
    out=dict(scope='EVIDENCE_CATALOG_ONLY_NOT_TRAINING_AUTHORIZATION',sources=sources,objectives={k:[dict(kind=x['kind'],scope=x['available_scoped_targets'][k],count=x['counts'].get(k,0)) for x in sources if k in x['available_scoped_targets']] for k in OBJECTIVES},training_allowed=False,formal_sc=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sumo',type=Path,nargs='*',default=[]);p.add_argument('--temporal',type=Path,nargs='*',default=[]);p.add_argument('--native',type=Path,nargs=2,metavar=('SOURCE','AUDIT'));p.add_argument('--output',type=Path,required=True);print(main(p.parse_args()))
