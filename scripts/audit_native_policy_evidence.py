#!/usr/bin/env python3
"""Recompute all primitive Native path cells and aggregate fixed-class labels.
Audit uses same independent interval replay machinery, not neural predictions.
"""
import argparse,json,sys,itertools,hashlib
from collections import Counter
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,PREFIX,verify_path,digest
from probe_native_lazy_policy_search import family

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return [json.loads(x) for x in p.read_text().splitlines()]
def audit(source,output):
    report=json.loads((source/'summary.json').read_text());files={'certificates.json':'certificate_sha256','candidate_evidence.jsonl':'labels_sha256','policy_evidence.jsonl':'policy_evidence_sha256','rows.jsonl':'rows_sha256'}
    if report.get('scope')!='FRESH_NATIVE_FINITE_CURVE_SEARCH_NOT_LEARNED_REA_OR_GENERAL_SC' or any(sha(source/f)!=report[k] for f,k in files.items()):raise ValueError('source scope or hash')
    if any(report.get(k) is not False for k in ('formal_sc','online_allowed','training_allowed')):raise ValueError('source authorization')
    cert=json.loads((source/'certificates.json').read_text());controls=family();prefix=cert['prefix'];end=prefix[-1]['endpoint'];tasks=load(source/'rows.jsonl');primitives=load(source/'candidate_evidence.jsonl');teacher=load(source/'policy_evidence.jsonl');pidx={(r['family'],r['receipt'],r['world'],r['tail']):r for r in primitives};tidx={(r['family'],r['receipt'],r['policy_id']):r for r in teacher}
    if len(pidx)!=len(primitives) or len(tidx)!=len(teacher):raise ValueError('duplicate evidence')
    pkeys=set();tkeys=set();candidate_counts=Counter();task_counts=Counter()
    for task in tasks:
        fam,receipt,worlds=(task[k] for k in ('family','receipt','worlds'));ids=tuple(worlds);pub=ids if receipt==1 else ('SILENCE',)
        if receipt not in (1,2) or set(ids)!={'upper','lower'}:raise ValueError('task roster')
        expected={','.join(f'{k}={v}' for k,v in zip(pub,seq)):dict(zip(pub,seq)) for seq in itertools.product(controls,repeat=len(pub))}
        if task['policies']!=expected:raise ValueError('policy roster')
        table={}
        for w in ids:
            pre=verify_path(INITIAL,prefix,[PREFIX],w,world_override=worlds[w])
            for k,u in controls.items():
                r=verify_path(end,cert['tails'][k],u,w,Q(1),True,world_override=worlds[w]);v='PASS' if pre['ok'] and r['ok'] else 'FAIL' if pre['endpoint_collision_proved'] or r['endpoint_collision_proved'] else 'UNKNOWN';slabs=pre['rows']+r['rows'];m=dict(road=min(s['road_lower'] for s in slabs),collision=min(s['collision_lower'] for s in slabs),friction=1-max(s['friction_upper'] for s in slabs)) if v=='PASS' else None
                key=(fam,receipt,w,k);pkeys.add(key);record=pidx[key]
                check=dict(world_definition=worlds[w],certificate_sha256=report['certificate_sha256'],verdict=v,margins=m,completion=4 if v=='PASS' else None,prefix_digest=digest(pre),tail_digest=digest(r),formal_sc=False,training_allowed=False)
                if any(record.get(f)!=x for f,x in check.items()):raise ValueError('primitive evidence mismatch')
                table[w,k]=record
        grouped={}
        for pid,policy in expected.items():
            cells={w:table[w,policy[w if receipt==1 else 'SILENCE']] for w in ids};vs={c['verdict'] for c in cells.values()};v='FAIL' if 'FAIL' in vs else 'UNKNOWN' if 'UNKNOWN' in vs else 'PASS';grouped[pid]=(cells,v)
        taskv=1 if any(v=='PASS' for _,v in grouped.values()) else 0 if all(v=='FAIL' for _,v in grouped.values()) else None;task_counts[str(taskv)]+=1
        for pid,(cells,v) in grouped.items():
            key=fam,receipt,pid;tkeys.add(key);r=tidx[key];expected_record=dict(public_policy=expected[pid],worlds=list(ids),candidate_verdict=v,candidate_viability=1 if v=='PASS' else 0 if v=='FAIL' else None,task_viability=taskv,margin_component_lower={k:min(c['margins'][k] for c in cells.values()) for k in ('road','collision','friction')} if v=='PASS' else None,completion_upper=4 if v=='PASS' else None,observation_clock=receipt,general_deferral=None,blocking_worlds=[w for w,c in cells.items() if c['verdict']=='FAIL'],unknown_worlds=[w for w,c in cells.items() if c['verdict']=='UNKNOWN'],certificate_sha256=report['certificate_sha256'],formal_sc=False,training_allowed=False)
            if any(r.get(k)!=x for k,x in expected_record.items()):raise ValueError('policy evidence mismatch')
            candidate_counts[v]+=1
    if pkeys!=set(pidx) or tkeys!=set(tidx):raise ValueError('incomplete replay')
    out=dict(status='REPLAYED_FIXED_CLASS_NATIVE_EVIDENCE_NOT_GENERAL_SC_OR_TRAINING_AUTHORIZATION',primitive_rows=len(pkeys),policy_rows=len(tkeys),task_viability=dict(task_counts),candidate_verdicts=dict(candidate_counts),general_deferral_labels=0,certificate_sha256=report['certificate_sha256'],policy_evidence_sha256=report['policy_evidence_sha256'],formal_sc=False,training_allowed=False,online_allowed=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(out);return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.source,a.output)
