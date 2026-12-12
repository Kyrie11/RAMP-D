#!/usr/bin/env python3
"""Inspect already computed V6 cells. No integration, no new proof or grant."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from export_native_prefix_v6 import common_prefix_cells

def run(source,out):
    source,out=map(Path,(source,out));s=json.loads((source/'summary.json').read_text());p=source/'rows.jsonl';h=file_sha(p)
    if h!=s['files'][p.name] or file_sha(source/'roster.json')!=s['files']['roster.json']:raise ValueError('source identity')
    roster=json.loads((source/'roster.json').read_text());spec={x['family']:x for x in roster};seen=set();counts=Counter();rows=[]
    for v in s['certificates'].values():
        if v['status']=='GENERATED' and file_sha(source/v['file'])!=v['sha256']:raise ValueError('certificate hash')
    for line in p.open():
        r=json.loads(line);family=r['family'];split=r['split'];e=r['evidence'];paths=r['paths'];task=r['task'];worlds=task['worlds']
        if family in seen or canonical_digest({k:v for k,v in r.items() if k!='digest'})!=r['digest'] or any(r[k]!=v for k,v in spec[family].items()):raise ValueError('family binding')
        seen.add(family);table={};blockers=Counter();slabs=Counter();axes=Counter();by_world=Counter();cert_missing=0
        for c in e:
            k=(c['world'],c['path_index']);z=c['constraint_evidence'];status=c['status']
            cert_key=canonical_digest(dict(initial=r['initial'],path=paths[c['path_index']],max_step_s=.0078125))
            if k in table or c['certificate']!=s['certificates'].get(cert_key):raise ValueError('cell binding')
            table[k]=status;counts[split+':cells:'+status]+=1
            if status=='PASS':by_world[c['world']]+=1
            if status!='UNKNOWN':continue
            if z is None:cert_missing+=1;blockers['NO_GENERATED_TUBE']+=1;continue
            for name,n in z['unproven_slabs'].items():
                if n: blockers[name]+=1;slabs[name]+=n
            for i in z['terminal_axes_uncontained']:axes[str(i)]+=1
            if not z['terminal_resource_clear']:blockers['TERMINAL_RESOURCE_CLEAR_UNPROVED']+=1
        recomputed=common_prefix_cells({w:z['observations'] for w,z in worlds.items()},paths,table)
        if recomputed!=r['common_control_prefix_cells']:raise ValueError('prefix table replay')
        for c in recomputed:counts[split+':prefix_cells:'+c['verdict']]+=1
        rows.append(dict(family=family,split=split,pass_paths_per_world={w:by_world[w] for w in worlds},all_worlds_have_individual_pass=all(by_world[w]>0 for w in worlds),public_policy_pass=any(c['verdict']=='PASS' for c in recomputed),unknown_cell_blockers=dict(blockers),unproven_slab_counts=dict(slabs),unknown_terminal_axes=dict(axes),missing_tube_cells=cert_missing,scope='UNPROVEN_OUTER_SLABS_NOT_PHYSICAL_FAILURE'))
    if seen!=set(spec) or any(s['counts'].get(k)!=v for k,v in counts.items()):raise ValueError('summary count mismatch')
    out.mkdir(parents=True,exist_ok=False);dest=out/'rows.jsonl';dest.write_text(''.join(json.dumps(r)+'\n' for r in rows));res=dict(scope='V6_NATIVE_EVIDENCE_DIAGNOSTICS_NO_NEW_INTEGRATION',source_sha256=h,counts=dict(counts),families=len(rows),all_worlds_individual_pass=sum(r['all_worlds_have_individual_pass'] for r in rows),public_policy_pass=sum(r['public_policy_pass'] for r in rows),files={dest.name:file_sha(dest)},training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
