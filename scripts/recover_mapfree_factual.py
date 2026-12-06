#!/usr/bin/env python3
"""Recover only map-independent motion proxies from previously rejected scenes.
Never merge into geometry labels, never authorize training automatically.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import stream_records,geometry_coverage,validate_manifest,canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.derived_supervision import raw_sampled_speed_rows
from rampd_core.datasets.sampled_label_contract import first_sample_support

def rows(record,horizon=30):
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];times=m['timestamps'];end=min(k+horizon,len(times)-1)
    if scene['map_context'] is not None or not 0<=k<end or scene['map_metadata'].get('scope')!='OFFLINE_FACTUAL_WITHOUT_MAP_NOT_SUPPORT':raise ValueError('factual-only source contract')
    for r in raw_sampled_speed_rows(record,horizon):
        yield dict(r,label_type='speed_drop',raw_source_replayed=True,training_allowed=False,geometry_known=False,online_allowed=False)
    for t in scene['tracks']:
        if t['is_sdc'] or t['category']!='vehicle':continue
        cur=t['states'][k];fields=('x','y','vx','vy')
        if not cur['valid'] or any(cur.get(f) is None or not math.isfinite(cur[f]) for f in fields) or math.hypot(cur['vx'],cur['vy'])>=.3:continue
        support=first_sample_support([math.hypot(s['x']-cur['x'],s['y']-cur['y'])>=.5 if s['valid'] and all(s.get(f) is not None and math.isfinite(s[f]) for f in ('x','y')) else None for s in t['states'][k+1:end+1]])
        yield dict(label_type='start',scenario_id=m['scenario_id'],split=m['split'],source_digest=m['source_digest'],actor_id=str(t['track_id']),cutoff=times[k],sample_times=times[k:end+1],first_sampled_start=support,scope='MAPFREE_FACTUAL_START_NOT_QUEUE_OR_CAUSAL',raw_source_replayed=True,training_allowed=False,geometry_known=False,online_allowed=False,formal_sc=False)

def run(source,manifest,output,*,stream=stream_records):
    d=json.loads((source/'summary.json').read_text());m=json.loads(manifest.read_text());validate_manifest(m)
    if file_sha(manifest)!=d['raw_source_sha256']:raise ValueError('manifest byte identity')
    a=d['geometry_admission'];accepted=set(a['accepted_ids']);bad={r['scenario_id'] for r in a['rejected']}
    if geometry_coverage(m,a['requested_ids'],accepted,a['rejected'])!=a:raise ValueError('admission identity')
    if not bad:raise ValueError('nothing to recover')
    output.mkdir(parents=True,exist_ok=False);seen=set();counts=Counter();p=output/'mapfree_motion.jsonl'
    with p.open('x') as f:
        for rec in stream(m,selected_ids=bad,factual_without_map=True):
            meta=rec['scene']['manifest'];sid=meta['scenario_id']
            if sid not in bad or sid in seen:raise ValueError('recovery roster')
            seen.add(sid)
            for r in rows(rec):
                r['digest']=canonical_digest(r);f.write(json.dumps(r,allow_nan=False)+'\n');counts[r['split']+':'+r['label_type']]+=1
    if seen!=bad:raise ValueError('missing recovered scenes')
    s=dict(status='MAPFREE_REVIEW_COMPLETE',recovered_ids=sorted(seen),counts=dict(counts),source_summary_sha256=file_sha(source/'summary.json'),manifest_sha256=file_sha(manifest),output_sha256=file_sha(p),geometry_admitted=False,training_allowed=False,formal_sc=False)
    (output/'summary.json').write_text(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print({k:v for k,v in run(a.source,a.manifest,a.output).items() if k!='recovered_ids'})
