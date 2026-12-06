#!/usr/bin/env python3
"""Sample exact raw records and independently regenerate their stored labels."""
import argparse,json,random,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import stream_records,validate_manifest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.derived_supervision import raw_geometry_labels,raw_sampled_speed_rows,raw_queue_context_rows


def run(source,manifest,n=20,seed=7):
    if n<2:raise ValueError('sample size')
    s=json.loads((source/'summary.json').read_text());m=json.loads(manifest.read_text());validate_manifest(m)
    if not s['raw_source_replayed'] or file_sha(manifest)!=s['raw_source_sha256']:raise ValueError('raw manifest identity')
    rng=random.Random(seed);groups=defaultdict(list);expected={};seen=set()
    for name in ('geometry_signal','raw_speed_drop','raw_queue_context'):
        p=source/(name+'.jsonl')
        if file_sha(p)!=s['output_sha256'][p.name]:raise ValueError('file hash')
        if name=='geometry_signal':
            for l in p.open():
                r=json.loads(l);groups[r['split'],bool(r['resource_id']),any(v is True for a in r['occupancy'] for v in a['sampled_contact'])].append(r['scenario_id'])
    # stratify by split, resource and positive contact, sample deterministically
    selected=set();keys=sorted(groups)
    while len(selected)<n and keys:
        for key in list(keys):
            if len(selected)>=n:break
            g=groups[key];i=rng.randrange(len(g));selected.add(g.pop(i))
            if not g:keys.remove(key)
    for name in ('geometry_signal','raw_speed_drop','raw_queue_context'):
        p=source/(name+'.jsonl');rows=defaultdict(list)
        for l in p.open():
            r=json.loads(l)
            if r['scenario_id'] in selected:rows[r['scenario_id']].append(r)
        expected[name]=rows
    counts=defaultdict(int)
    for record in stream_records(m,selected_ids=selected):
        sid=record['scene']['manifest']['scenario_id'];seen.add(sid)
        q=[raw_geometry_labels(record)];v=list(raw_sampled_speed_rows(record));u=list(raw_queue_context_rows(record))
        for row in v:row['raw_source_replayed']=True
        for name,z in [('geometry_signal',q),('raw_speed_drop',v),('raw_queue_context',u)]:
            if z!=expected[name][sid]:raise ValueError('raw sample mismatch '+sid+' '+name)
            counts[name]+=len(z)
    if seen!=selected:raise ValueError('missing sample')
    return dict(scope='SAMPLED_RAW_REGENERATION_SAME_FORMULAS_NOT_INDEPENDENT_GEOMETRIC_ORACLE',scenarios=len(seen),scenario_ids=sorted(seen),rows=dict(counts),manifest_sha256=file_sha(manifest),training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--samples',type=int,default=20);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source,a.manifest,a.samples);a.output.write_text(json.dumps(r,indent=2));print(r)
