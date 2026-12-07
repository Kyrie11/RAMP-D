#!/usr/bin/env python3
"""Task Value server trace audit. No new native proof or formal training rights."""
import argparse,json,hashlib,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from audit_dynamic_online_value import run as audit_v2

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(root):
    out=[];stages=[];identities={};unique=set()
    for n in (12,24):
        p=root/f'dynamic_v2_{n}';a=audit_v2(p);f=json.loads((p/'families.json').read_text());s=json.loads((p/'summary.json').read_text())
        for r,ar in zip(f,a['rows']):
            m=r['modes'];pair=ar['pre_post_pair'];pre={tuple(map(tuple,q['path'])):q for q in m['persistent_pre']['scores']};post={tuple(map(tuple,q['path'])):q for q in m['feedback']['scores']}; common=pre.keys()&post.keys()
            if pair['unpaired_candidates'] or not common:raise ValueError('incomplete paired experiment')
            if n==12:unique.update((r['task_digest'],k) for k in common)
            out.append(dict(budget=n,family=r['family'],task_digest=r['task_digest'],same_order={k:v['verification_order']==m['cheap']['verification_order'] for k,v in m.items() if k!='fixed'},reference_counts=dict(Counter(q['status'] for q in r['reference_records'])),reference_bundles=r['teacher']['feasible'],pair_count=len(common),max_score_delta=max(abs(pre[k]['score']-post[k]['score']) for k in common),event_changes={name:sum(pre[k][name]!=post[k][name] for k in common) for name in ('cooccupancy_fraction','any_cooccupancy','reentry_overlap_upper')},history_used=any(q['history_used'] for q in post.values()),gate={k:dict(triggered=v['scoring']['gate_triggered'],scored=len(v['scores'])) for k,v in m.items() if k.startswith('gated_')},delayed_actors=m['adapter_delayed']['actor_ids'],estimated=m['adapter_delayed']['estimated']))
        identities[str(n)]=dict(source=a['source_sha256'],weights=s['weights'])
    p=root/'refinement_review'/'rows.json'
    for r in json.loads(p.read_text()):
        if sum(s['checks'] for s in r['stages'])!=r['checks'] or sum(s['integrations'] for s in r['stages'])!=r['integrations']:raise ValueError('stage work accounting')
        for j,s in enumerate(r['stages']):
            stages.append(dict(family=r['family'],budget_s=r['budget_s'],stage_index=j,stage=s['stage'],prior_checks=sum(t['checks'] for t in r['stages'][:j]),prior_integrations=sum(t['integrations'] for t in r['stages'][:j]),observed_checks=s['checks'],observed_integrations=s['integrations'],observed_seconds=s['seconds'],outcome=s['result'],slice_overrun=s['overrun'],final_certified=r['completion_certified'],scope='OBSERVED_SCHEDULE_NOT_COUNTERFACTUAL_ACTION_VALUE',training_allowed=False))
    p2=root/'managed_start_budgeted'/'families.json';ep=json.loads(p2.read_text())[0]['managed_execution'];trace=[t for e in ep for t in e['trace']];later=[t for e in ep for t in e['trace'][1:]]
    return dict(scope='TASK_VALUE_SERVER_TRACE_REVIEW_NOT_NEW_NATIVE_REPLAY',identities=identities,rows=out,unique_paired_candidates=len(unique),paired_rows=sum(r['pair_count'] for r in out),nonfixed_orders=sum(len(r['same_order']) for r in out),equal_orders=sum(sum(r['same_order'].values()) for r in out),managed=dict(worlds=len(ep),completed=sum(e['completed'] for e in ep),cycles=len(trace),later_cycles=len(later),later_checks=sum(t['checks'] for t in later),later_integrations=sum(t['integrations'] for t in later)),stage_source_sha256=sha(p),stage_receipts=stages,formal_sc=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print({k:r[k] for k in ('paired_rows','unique_paired_candidates','nonfixed_orders','equal_orders','managed')})
