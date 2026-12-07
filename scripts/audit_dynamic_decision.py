#!/usr/bin/env python3
"""Reuse uploaded root tables; diagnose rank dominance and finite search value."""
import argparse,json,sys,hashlib,collections,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import digest
from rampd_core.learning.finite_discovery_audit import audit_replay,exclusion_targets
from probe_multistage_search_value import nominal_penalty

def path(p):return tuple(tuple(u) for u in p)

def run(source,history=None):
    file=source/'families.json';summary=json.loads((source/'summary.json').read_text());rows=[];tot=collections.Counter();budgets=(4,8,12,16,20,24)
    if summary.get('gated') or summary.get('stop_impossible'):raise ValueError('legacy static ranking replay only; use audit_dynamic_online_value for gated runs')
    for f in json.loads(file.read_text()):
        t=f['task'];ws=tuple(t['worlds']);bank=tuple(map(path,f['bank']));v={(r['world'],path(r['path'])):r['status'] for r in f['reference_records']};cells=[(w,p) for p in bank for w in ws]
        if digest(t)!=f['task_digest'] or len(v)!=len(f['reference_records']) or set(v)!=set(cells):raise ValueError('task/table binding')
        cheap={c:nominal_penalty(t,*c) for c in cells};base=audit_replay(t,ws,bank,v,cheap)
        modes={};scope=dict(cheap_min=min(cheap.values()),cheap_max=max(cheap.values()))
        for mode,m in f['modes'].items():
            s={path(q['path']):-q['score'] for q in m['scores']};p=None if mode=='fixed' else {c:cheap[c]+max(0.,s.get(c[1],0.)) for c in cells}
            replay=audit_replay(t,ws,bank,v,p,max_checks=summary['max_checks']);same=[(q['world'],q['path']) for q in replay['order']]==[(q['world'],q['path']) for q in audit_replay(t,ws,bank,v,cheap,max_checks=summary['max_checks'])['order']]
            ranges=(min(s.values()),max(s.values())) if s else None
            curve={str(k):audit_replay(t,ws,bank,v,p,max_checks=k)['bundle_found'] for k in budgets}
            modes[mode]=dict(replay=replay,actual_checks=m['checks'],actual_integrations=m['integrations'],matches_actual=(replay['checks']==m['checks'] and replay['unique_prefixes']==m['integrations'] and replay['bundle_found']==m['certified']),same_order_as_cheap=same,curve=curve,score_range=ranges,scoring_s=m['scoring'].get('elapsed_s'),estimated=m['estimated'],actors=m['actor_ids'])
            tot['matched']+=modes[mode]['matches_actual'];tot['comparisons']+=1
            if s:tot['scored_modes']+=1;tot['identical_order']+=same
        # Include unresolved tasks: don't invent discoverability labels for them.
        exclusion=[]
        for n in (0,4,8,12,16):exclusion.extend(dict(observed_count=n,observed=[dict(world=w,path=p,status=v[w,p]) for w,p in cells[:n]],**r) for r in exclusion_targets(t,ws,bank,v,cells[:n]))
        tot['exclusion_rows']+=len(exclusion);tot['retiring_rows']+=sum(r['retired_at_fixed_resolution']>0 for r in exclusion);tot['unknown_retiring_rows']+=sum(r['unknown_retired']>0 for r in exclusion);tot['fail_retiring_rows']+=sum(r['physical_fail_witness_retired']>0 for r in exclusion)
        rows.append(dict(family=f['family'],**scope,modes=modes,exclusion=exclusion,reference=f['reference_certified']))
    hr={}
    if history:
        eps=json.loads((history/'episodes.json').read_text())
        for e in eps:
            scores=[q for r in e['records'] for q in r['work']['prediction_work'].get('scores',[])];mem=[q for r in e['records'] for q in r['resource_history']['rows'] if q['key'][1]=='ego']
            hr[e['mode']]=dict(scores=len(scores),nonzero_reentry=sum(q.get('reentry_overlap_upper',0)>0 for q in scores),unknown_other_contact=sum(len(q['contact_allowed'])>1 for q in mem),other_contact_rows=len(mem),checks=sum(r['checks'] for r in e['records']),integrations=sum(r['integrations'] for r in e['records']),controls=[r['control'] for r in e['records']])
    return dict(scope='OFFLINE_REPLAY_NOT_NATIVE_NOT_TRAINING_OR_AUTHORIZATION',source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),totals=dict(tot),rows=rows,history=hr,training_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--history',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source,a.history);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(r['totals'])
