#!/usr/bin/env python3
"""Extend V6 finite banks using the pre-existing certified-reference bank.
Reuse old cells and certificate bytes. Only new path/world cells are checked;
replay any complete witness independently. The original six family identities
and constraints are unchanged. Anchor is evaluation-only, never new training.
"""
import argparse,json,sys
from collections import Counter
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from export_native_prefix_v6 import common_prefix_cells

def extend_paths(old,reference):
    result=[tuple(tuple(u) for u in p) for p in old];seen=set(result)
    if len(result)!=len(seen):raise ValueError('duplicate old controls')
    for p in reference:
        p=tuple(tuple(u) for u in p)
        if p not in seen:result.append(p);seen.add(p)
    if len(result)>16:raise ValueError('finite enumeration limit')
    return result

def run(source,out,*,anchor_only=False):
    from probe_multistage_velocity_planner import task_and_bank
    from rampd_core.curved_branch_reference import INITIAL,generate
    from rampd_core.multistage_resource_planner import verify_candidate,check_public,validate_task
    from rampd_core.certificate import replay_certificate
    source,out=Path(source).resolve(),Path(out).resolve();s=json.loads((source/'summary.json').read_text());p=source/'rows.jsonl';h=file_sha(p)
    if h!=s['files'][p.name] or file_sha(source/'roster.json')!=s['files']['roster.json'] or s['training_allowed'] is not False:raise ValueError('source binding')
    specs={r['family']:r for r in json.loads((source/'roster.json').read_text())};old=list(map(json.loads,p.open()))
    if len(old)!=s['families'] or len(specs)!=len(old) or {r['family'] for r in old}!=set(specs):raise ValueError('source roster')
    for r in old:
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or any(r[k]!=v for k,v in specs[r['family']].items()) or r['initial']!=INITIAL:raise ValueError('source row')
        table={(c['world'],c['path_index']):c['status'] for c in r['evidence']}
        if len(table)!=len(r['evidence']) or common_prefix_cells({w:z['observations'] for w,z in r['task']['worlds'].items()},r['paths'],table)!=r['common_control_prefix_cells']:raise ValueError('source policy table')
        for c in r['evidence']:
            path=r['paths'][c['path_index']];key=canonical_digest(dict(initial=INITIAL,path=path,max_step_s=.0078125))
            if c['certificate']!=s['certificates'][key]:raise ValueError('source certificate/path linkage')
    refs={}
    for key,v in s['certificates'].items():
        if v['status']=='GENERATED' and file_sha(source/v['file'])!=v['sha256']:raise ValueError('source certificate bytes')
        refs[key]=dict(v,root=str(source))
    anchor,bank=task_and_bank();out.mkdir(parents=True,exist_ok=False);(out/'certificates').mkdir();counts=Counter();checked={};rows=[]
    def replay(c):
        k=canonical_digest(c)
        if k not in checked:checked[k]=replay_certificate(c).ok
        return checked[k]
    def get(path):
        key=canonical_digest(dict(initial=INITIAL,path=path,max_step_s=.0078125))
        if key not in refs:
            try:z=generate(INITIAL,path,max_step_s=.0078125)
            except ValueError as e:
                if not str(e).startswith('Native UNKNOWN:'):raise
                refs[key]=dict(status='UNKNOWN',reason=str(e),root=str(out))
            else:
                fn=out/'certificates'/(key+'.json');fn.write_text(json.dumps(z,allow_nan=False));refs[key]=dict(status='GENERATED',root=str(out),file=str(fn.relative_to(out)),sha256=file_sha(fn));counts['new_tubes']+=1
        ref=refs[key]
        return ref,None if ref['status']!='GENERATED' else json.loads((Path(ref['root'])/ref['file']).read_text())
    def cell(task,w,path,i):
        ref,z=get(path);res=None if z is None else verify_candidate(task,INITIAL,path,z,w,replay=replay);status='UNKNOWN' if res is None else res['status'];counts['new_world_cells']+=1
        return dict(world=w,path_index=i,status=status,certificate=ref,margin_components=res['margin_components'] if status=='PASS' else None,constraint_evidence=None if res is None else res['constraint_evidence'],proof_digest=None if res is None else canonical_digest(res))
    for family,split,task,paths,prior in [('historical_anchor','evaluation_only',anchor,extend_paths([],bank),None)]+([] if anchor_only else [(r['family'],r['split'],r['task'],extend_paths(r['paths'],bank),r) for r in old]):
        validate_task(task);worlds=tuple(task['worlds']);n=0 if prior is None else len(prior['paths']);e=[] if prior is None else [dict(c,certificate=dict(c['certificate'],root=str(source))) for c in prior['evidence']]
        for i in range(n,len(paths)):
            for w in worlds:e.append(cell(task,w,paths[i],i))
        table={(c['world'],c['path_index']):c['status'] for c in e};prefix=common_prefix_cells({w:task['worlds'][w]['observations'] for w in worlds},paths,table)
        # A new witness must pass original public-control and continuous checks
        # in every world; no cached verdict may substitute final replay.
        witnessed=set()
        for c in prefix:
            if c['witness'] is None:continue
            pol={w:paths[i] for w,i in c['witness'].items()};check_public(task,worlds,pol,0)
            for w,i in c['witness'].items():
                if (w,i) in witnessed:continue
                _,z=get(paths[i]);v=verify_candidate(task,INITIAL,paths[i],z,w)
                if v['status']!='PASS':raise ValueError('independent witness replay failed')
                witnessed.add((w,i))
        good=[c['time_s'] for c in prefix if c['verdict']=='PASS'];possible=[c['time_s'] for c in prefix if c['verdict']!='FAIL']
        row=dict(family=family,split=split,task=task,initial=INITIAL,paths=paths,source_row_digest=None if prior is None else prior['digest'],evidence=e,common_control_prefix_cells=prefix,restricted_bank_viability=1 if good else -1 if possible else 0,declared_task_viability_positive=1 if good else None,common_control_prefix_lower_s=max(good) if good else None,common_control_prefix_upper_in_bank_s=max(possible) if possible else None,general_deferral=None,independently_replayed_witness_cells=len(witnessed),training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);rows.append(row);counts[split+':families']+=1;counts[split+':positive_families']+=bool(good)
        # Do not spend more native work if the known reference anchor fails.
        if prior is None and not good:break
    dest=out/'rows.jsonl';dest.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));res=dict(scope='EXISTING_NATIVE_FINITE_BANK_EXTENSION_NOT_GENERAL_DEFERRAL',source_sha256=h,counts=dict(counts),families=len(rows),anchor_pass=rows[0]['declared_task_viability_positive']==1,extension_completed=not anchor_only and len(rows)==len(old)+1,general_deferral_labels=0,files={dest.name:file_sha(dest)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--anchor-only',action='store_true');a=p.parse_args();print(json.dumps(run(a.source,a.output,anchor_only=a.anchor_only),indent=2))
