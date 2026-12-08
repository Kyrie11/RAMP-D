#!/usr/bin/env python3
"""Paired same-certificate candidate verification. Final validation independent.
No claim of general runtime or changes in certified policy.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import verify_candidate,_SlabMemo,check_public
from rampd_core.curved_branch_reference import INITIAL,digest
from rampd_core.certificate import replay_certificate

def run(source,repeats=3):
    report=json.loads((source/'summary.json').read_text());task=report['task'];policy=json.loads((source/'root_policy.json').read_text());ws=tuple(task['worlds']);check_public(task,ws,{w:policy[w]['path'] for w in ws},0)
    if digest(task)!=report['task_digest']:raise ValueError('task identity')
    def evaluate(enabled):
        memo=_SlabMemo() if enabled else None;cache={};t=time.perf_counter();results={}
        def replay(c):
            h=digest(c)
            if h not in cache:cache[h]=replay_certificate(c).ok
            return cache[h]
        for w in ws:
            p=policy[w];results[w]=verify_candidate(task,INITIAL,p['path'],p['certificates'],w,replay=replay,_slab_memo=memo)
        return results,dict(seconds=time.perf_counter()-t,certificate_replays=len(cache),memo=None if memo is None else dict(hits=memo.hits,misses=memo.misses,segments=memo.segments))
    rows=[];ref=None
    for i in range(repeats):
        pair={}
        for enabled in (False,True) if i%2==0 else (True,False):
            result,info=evaluate(enabled);pair[str(enabled).lower()]=info
            if ref is None:ref=result
            if result!=ref or any(x['status']!='PASS' for x in result.values()):raise ValueError('evidence mismatch')
        rows.append(pair)
    return dict(scope='SAME_CERTIFICATES_CANDIDATE_CHECK_ONLY_NOT_END_TO_END',task_digest=report['task_digest'],worlds=len(ws),repeats=repeats,all_evidence_equal=True,rows=rows,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();r=run(a.source,a.repeats);a.output.write_text(json.dumps(r,indent=2));print(r)
