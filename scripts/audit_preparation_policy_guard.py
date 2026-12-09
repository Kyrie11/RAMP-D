#!/usr/bin/env python3
"""Use already computed Preparation predictions to audit hypothetical commitment
choices against the original exact restricted teacher; no refit/new labels.
The exact solver is the policy reference, not a learned or physical certificate.
"""
import argparse,json,math,time,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from audit_preparation_task_signal import source_of
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from run_task_policy_pilot import make_game
from rampd_core.preparation_deferral_teacher import solve

def run(source,fit,out):
    source,fit,out=map(Path,(source,fit,out));s=json.loads((source/'summary.json').read_text());f=json.loads((fit/'summary.json').read_text());p=source/'rows.jsonl';pred=fit/'predictions.jsonl'
    if s['files']['rows.jsonl']!=file_sha(p) or f['source_sha256']!=file_sha(p) or f['source_summary_sha256']!=file_sha(source/'summary.json') or f['exact_replay'] is not True or f['training_allowed'] is not False:raise ValueError('source/prediction receipt mismatch')
    labels={};timing=[]
    for line in p.open():
        r=json.loads(line)
        if r['split']!='validation':continue
        key=(r['family'],r['profile'])
        if key in labels or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or r['source_digest']!=canonical_digest(r['source']):raise ValueError('row identity')
        g=make_game(r['family']);prep={(int(i.split(':')[0]),i.split(':')[1]):tuple(map(Q,v)) for i,v in r['preparation_intervals'].items()}
        if source_of(g)!=r['source']:raise ValueError('game identity')
        start=time.perf_counter_ns();exact=solve(g,prep);timing.append((time.perf_counter_ns()-start)/1e6)
        if exact!=r['targets']:raise ValueError('exact replay')
        labels[key]=exact
    groups=defaultdict(list);seen=set()
    for line in pred.open():
        r=json.loads(line);key=(r['family'],r['profile']);grp=(r['model'],r['seed']);k=grp+key;v=labels[key]
        t=None if v['latest_decision_s'] is None else float(Q(v['latest_decision_s']))
        if k in seen or r['viable'] is not v['viable'] or r['deadline_s']!=t or not all(math.isfinite(r[x]) for x in ('probability','predicted_deadline_s')) or not 0<=r['probability']<=1:raise ValueError('prediction identity')
        seen.add(k);wait=max(0.,min(12.,r['predicted_deadline_s']));accept=r['probability']>=.5
        groups[grp].append(dict(family=key[0],profile=key[1],viable=v['viable'],accept=accept,wait_s=wait,exact_deadline_s=t,late=None if t is None else wait>t,guarded_wait_s=None if t is None else min(wait,t),guarded_viable=v['viable']))
    if len(labels)!=f['validation_rows'] or not groups or any({(r['family'],r['profile']) for r in v}!=set(labels) for v in groups.values()):raise ValueError('missing predictions')
    by={};rows=[]
    for (method,seed),rr in groups.items():
        viable=[r for r in rr if r['viable']];accepted=[r for r in rr if r['accept']];both=[r for r in viable if r['accept']]
        by[f'{method}:{seed}']=dict(rows=len(rr),viable=len(viable),unguarded_false_viable=sum(not r['viable'] for r in accepted),unguarded_false_reject=sum(not r['accept'] for r in viable),late_among_all_viable=sum(r['late'] for r in viable),late_among_accepted_viable=sum(r['late'] for r in both),accepted_viable=len(both),guarded_late=0,guarded_exact_solver_used_for_every_row=True)
        rows.extend(dict(r,model=method,seed=seed) for r in rr)
    report=dict(scope='HYPOTHETICAL_RESTRICTED_FORCED_WAIT_DECISIONS_NOT_PHYSICAL_OR_FULL_C4',source_sha256=file_sha(p),predictions_sha256=file_sha(pred),families=len({k[0] for k in labels}),rows=len(labels),solver_ms=dict(median=float(np.median(timing)),p95=float(np.percentile(timing,95)),max=max(timing)),results=by,notes=['prediction files are prior V3 diagnostic predictions, no checkpoint inference timing','guard is exact bound and uses original full declared support; zero misses by construction, not learned gain','safe staging and common schedule class only; no general continuous deferral','clamp learned wait to [0,12] for hypothetical policy, exact infeasible rows are rejected'],training_allowed=False,online_allowed=False,formal_sc=False)
    out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));(out/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.fit,a.output),indent=2))
