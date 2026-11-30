#!/usr/bin/env python3
"""Replay every declared source and independently check public/target binding."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import supervision,IDS
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

def audit(source,out):
    runs={};stats=Counter();frames={};MARK={None:0,'RED':0,'A':1,'B':2}
    for line in (source/'source_runs.jsonl').open():
        r=json.loads(line);split='training' if r['family']<6 else 'validation';list(supervision(r,split));d=r['digest']
        if d in runs:raise ValueError('duplicate source run')
        runs[d]=r;stats[split+'_runs']+=1
    def mark(fr,k,h,head):
        a=fr[k]['command'] if head=='event' else fr[k]['observed']['e']
        for z in range(1,h+1):
            b=fr[k+z]['command'] if head=='event' else fr[k+z]['observed']['e']
            if a!=b:return 1+3*(z-1)+MARK[b['direction'] if head=='event' else b]
        return 0
    seen=set();horizons=set()
    for split in ('training','validation'):
        for line in (source/(split+'.jsonl')).open():
            q=json.loads(line);d=q['source_run_digest'];k=q['cutoff_tick'];h=q['horizon'];r=runs[d];fr=r['frames'];horizons.add(h)
            if q['digest']!=canonical_digest({a:b for a,b in q.items() if a!='digest'}) or q['split']!=split or (r['family']<6)!=(split=='training') or q['family']!=r['family'] or q['actor_ids']!=list(IDS) or not 0<=k<k+h<len(fr) or (d,k) in seen:raise ValueError('identity / split / clock')
            seen.add((d,k));hist=[dict(tick=f['tick'],progress=[f['state'][a] for a in IDS],ego_signal=f['observed']['e']) for f in fr[max(0,k-7):k+1]]
            if q['inputs']!=dict(public_history=hist,green_ticks=r['green'],candidate_ego_wait=r['wait']):raise ValueError('public prefix mismatch')
            target=dict(command_mark=mark(fr,k,h,'event'),observation_mark=mark(fr,k,h,'obs'),occupancy=[[fr[k+j]['occupancy'][a] for a in IDS] for j in range(1,h+1)],response_causes=fr[k]['cause_flags'])
            if q['targets']!=target or q['model_training_allowed']!=(split=='training') or q['real_world_training_allowed'] is not False or q['formal_sc'] is not False or q['domain']!='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE':raise ValueError('teacher/domain mismatch')
            stats[split+'_rows']+=1
    if len(horizons)!=1:raise ValueError('mixed horizon')
    h=next(iter(horizons))
    if seen!={(d,k) for d,r in runs.items() for k in range(len(r['frames'])-h)}:raise ValueError('incomplete label roster')
    out.mkdir(parents=True,exist_ok=False);report=dict(status='DECLARED_LABEL_REPLAY_PASS',domain='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE',files={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')},counts=dict(stats),horizon=h,formal_sc=False,real_world_training_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.source,a.output)
