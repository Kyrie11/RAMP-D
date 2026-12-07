#!/usr/bin/env python3
"""Replay the same two branch paths in two V2 tasks. Resource and physical
slack diagnostics are distinct; no UNKNOWN is reclassified as FAIL."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,generate,digest
from rampd_core.multistage_resource_planner import verify_candidate

def run(source):
 f=source/'families.json';raw=json.loads(f.read_text());out=[];cache={}
 for r in raw:
    if r['family'] not in ('start','return'):continue
    t=r['task'];assert digest(t)==r['task_digest'];table={(q['world'],tuple(map(tuple,q['path']))):q for q in r['reference_records']}
    for w,k in [('0',3),('2',4)]:
        p=tuple(map(tuple,r['bank'][k]));cert=cache.get(p)
        if cert is None:cert=cache[p]=generate(INITIAL,p,max_step_s=.03125)
        v=verify_candidate(t,INITIAL,p,cert,w);old=table[w,p]
        if v['status']!=old['status'] or v['margin_components']!=old['margin_components']:raise ValueError('reference verdict/components mismatch')
        out.append(dict(family=r['family'],world=w,path=p,status=v['status'],margin_components=v['margin_components'],constraint_evidence=v['constraint_evidence'],failed_slabs=v['failed_slabs'],terminal_accepted=v['terminal_accepted']))
 return dict(scope='NATIVE_REPLAY_OF_LOGGED_SELECTED_CELLS_NOT_COMPLETE_TABLE',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=out,unique_paths=len(cache),training_allowed=False,formal_sc=False,physical_authorization=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print([(x['family'],x['world'],x['status'],x['constraint_evidence']['unproven_slabs']) for x in r['rows']])
