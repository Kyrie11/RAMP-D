#!/usr/bin/env python3
"""Audit logged V2 ordering and paired forecast assignments; not a new Native replay."""
import argparse,json,hashlib,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.multistage_search_value import minimum_bundle

def path(p):return tuple(tuple(u) for u in p)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def run(source,partial=False):
    f=source/'families.json';summary=json.loads((source/'summary.json').read_text()) if (source/'summary.json').exists() else None
    if summary is None and not partial:raise ValueError('unfinished experiment; explicit --partial required')
    raw=json.loads(f.read_text());rows=[]
    if summary and len(raw)!=summary['families']:raise ValueError('family count')
    for r in raw:
        t=r['task'];ws=tuple(t['worlds']);bank=tuple(map(path,r['bank']));table={(q['world'],path(q['path'])):q['status'] for q in r['reference_records']}
        if digest(t)!=r['task_digest'] or len(table)!=len(r['reference_records']) or set(table)!={(w,p) for w in ws for p in bank}:raise ValueError('reference table')
        m={}
        for k,z in r['modes'].items():
            if 'verification_order' not in z:raise ValueError('V2 order trace required')
            seen=set();passed={};first=None
            for i,q in enumerate(z['verification_order'],1):
                c=(q['world'],path(q['path']));v=q['status']
                if c in seen or c not in table or v not in ('PASS','FAIL','UNKNOWN'):raise ValueError('verification roster')
                # A budget-aborted UNKNOWN may differ from the complete table.
                # Never treat it as an independently proven FAIL.
                if v!='UNKNOWN' and v!=table[c]:raise ValueError('independent table mismatch')
                seen.add(c)
                if v=='PASS':passed[c]=0.
                if first is None and minimum_bundle(t,ws,passed) is not None:first=i
            if z['certified'] and (first is None or z['checks']<first+len(ws)):raise ValueError('certification without final replay reserve')
            if summary and (z['checks']>summary['max_checks'] or z['certified'] and z['elapsed_s']>summary['budget_s']):raise ValueError('budget receipt')
            m[k]=dict(certified=z['certified'],delivered_seconds=z['elapsed_s'] if z['certified'] else None,first_bundle_candidate_checks=first,checks=z['checks'],integrations=z['integrations'],gate_triggered=z['scoring'].get('gate_triggered'),scored_candidates=len(z['scores']),finite_stop_reason=z.get('finite_stop_reason'))
        pair=None
        if 'persistent_pre' in r['modes'] and 'feedback' in r['modes']:
            a={path(q['path']):q for q in r['modes']['persistent_pre']['scores']};b={path(q['path']):q for q in r['modes']['feedback']['scores']};common=set(a)&set(b)
            if any(a[p]['assignment_receipt'] is None or a[p]['assignment_receipt']!=b[p]['assignment_receipt'] for p in common):raise ValueError('unmatched pre/post assignments')
            pair=dict(matched_candidates=len(common),unpaired_candidates=len(set(a)^set(b)),score_delta=[b[p]['score']-a[p]['score'] for p in sorted(common)])
        rows.append(dict(family=r['family'],reference=r['reference_certified'],modes=m,pre_post_pair=pair))
    roster=set.intersection(*(set(r['modes']) for r in rows)) if rows else set();curve={k:{str(b):sum(r['modes'][k]['delivered_seconds'] is not None and r['modes'][k]['delivered_seconds']<=b for r in rows)/len(rows) for b in (.1,.5,1,2,5,10,20)} for k in sorted(roster)}
    return dict(scope='LOGGED_V2_VALUE_AUDIT_NOT_NATIVE_REPLAY',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),partial=summary is None,families=len(rows),rows=rows,delivery_curve=curve,training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--partial',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source,a.partial);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print('V2_AUDIT',r['families'],r['partial'])
