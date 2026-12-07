#!/usr/bin/env python3
"""Create a NEW video-group split of visual semantics, not official benchmark.
No rule time, metric geometry, geographic independence or training release.
"""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path

def run(source,out):
    files=[source/'train_visual_semantics.jsonl',source/'val_visual_semantics.jsonl'];rows=[];seen=set();groups={};counts=Counter();source_hashes={}
    for p in files:
        source_hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for l in p.open():
            d=json.loads(l);name=d['file_name'];v=(d.get('video_info') or {}).get('vid_id')
            if name in seen or not d['visual_only'] or any(d.get(k) is not None for k in ('formal_rule_target','event_clock_target','metric_geometry_target')):raise ValueError('visual identity/permission')
            seen.add(name)
            split='quarantine' if not v else 'validation' if int(hashlib.sha256(('rampd-video-dev-v1:'+v).encode()).hexdigest()[:8],16)%5==0 else 'training'
            if v and groups.setdefault(v,split)!=split:raise ValueError('video overlap')
            rows.append(dict(new_split=split,source_official_split=d['split'],file_name=name,video_id=v,annotation_sha256=d['annotation_sha256'],row_sha256=hashlib.sha256(l.encode()).hexdigest(),visual_only=True,training_allowed=False));counts[split]+=1
    out.mkdir(parents=True,exist_ok=False);(out/'references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));result=dict(scope='NEW_VIDEO_GROUP_SPLIT_NOT_OFFICIAL_GPS_OR_SITE_ISOLATION',counts=dict(counts),groups=dict(Counter(groups.values())),source_hashes=source_hashes,reference_sha256=hashlib.sha256((out/'references.jsonl').read_bytes()).hexdigest(),training_allowed=False,formal_rule_labels=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
