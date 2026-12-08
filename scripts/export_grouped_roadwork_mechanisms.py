#!/usr/bin/env python3
"""Bound visual-only templates to prior video split and stratified group sample.
No image pixel verification, metric geometry, rule applicability or clock labels.
Reuse earlier semantic export rather than re-read images/masks.
"""
import argparse,collections,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.roadwork_templates import template_from_manifest_row
from rampd_core.datasets.factual_dataset import file_sha

def mechanisms(d):
    tags=set((d.get('scene_level_tags') or {}).get('travel_alteration') or []);objs=d['objects'];cats={o['category'] for o in objs};texts={str((o.get('source_attributes') or {}).get('sign_text') or '').upper().strip() for o in objs}
    m=[]
    if 'Partially Blocked' in tags or 'Lane Shift' in tags:m.append('NARROW_OR_SHIFT')
    if 'Fully Blocked' in tags or 'ROAD CLOSED' in texts or 'DETOUR' in texts:m.append('CLOSURE_OR_ALTERNATIVE')
    if 'Arrow Board' in cats:m.append('DIRECTION_CUE')
    if any('worker' in c.lower() or 'police' in c.lower() for c in cats) or 'STOP' in texts or 'SLOW' in texts:m.append('HUMAN_CONTROL_CUE')
    return m

def run(source,groups,out,per_group=6):
    if not 1<=per_group<=100:raise ValueError('bounded sample')
    g=json.loads((groups/'summary.json').read_text());rp=groups/'references.jsonl';names=('train_visual_semantics.jsonl','val_visual_semantics.jsonl')
    if file_sha(rp)!=g['reference_sha256'] or g.get('formal_rule_labels') is not False or g['source_hashes']!={n:file_sha(source/n) for n in names}:raise ValueError('split/source binding')
    refs={};video_split={}
    for r in map(json.loads,rp.open()):
        if r['file_name'] in refs or not r['visual_only'] or r['training_allowed'] is not False:raise ValueError('reference identity')
        if r['video_id'] and video_split.setdefault(r['video_id'],r['new_split'])!=r['new_split']:raise ValueError('video leakage')
        refs[r['file_name']]=r
    candidates=collections.defaultdict(list);seen=set();available=collections.Counter();bad=collections.Counter()
    for name in names:
        with (source/name).open() as f:
            for line in f:
                d=json.loads(line);r=refs[d['file_name']];vid=r['video_id'];split=r['new_split']
                if d['file_name'] in seen or hashlib.sha256(line.encode()).hexdigest()!=r['row_sha256'] or d['annotation_sha256']!=r['annotation_sha256'] or d['split']!=r['source_official_split'] or (d.get('video_info') or {}).get('vid_id')!=vid or any(d[k] is not None for k in ('formal_rule_target','event_clock_target','metric_geometry_target')):raise ValueError('row binding')
                seen.add(d['file_name'])
                if split=='quarantine':continue
                for mech in mechanisms(d):
                    available[split+':'+mech]+=1
                    if any(o.get('bbox_geometry_usable') is not True for o in d['objects']):bad[split+':'+mech]+=1;continue
                    key=(split,mech);candidates[key].append((hashlib.sha256(('rw-mech-v1:'+d['file_name']).encode()).hexdigest(),vid,d))
    if seen!=set(refs):raise ValueError('reference coverage')
    out.mkdir(parents=True,exist_ok=False);counts=collections.Counter();selected=[]
    for (split,mech),cs in sorted(candidates.items()):
        used=set()
        for _,vid,d in sorted(cs,key=lambda x:x[0]):
            if vid in used:continue
            row=dict(group=vid,source_annotation_sha256=d['annotation_sha256'],source_split=d['split'],file_name=d['file_name'],image_id=d['image_id'],scene_tags=d.get('scene_level_tags'),description=d.get('scene_description'),objects=[dict(id=o['annotation_id'],category=o['category'],attributes=o.get('source_attributes'),bbox=o['bbox'],bbox_usable=o['bbox_geometry_usable']) for o in d['objects']]);t=template_from_manifest_row(row)
            selected.append(dict(mechanism=mech,development_split=split,source_row_sha256=refs[d['file_name']]['row_sha256'],template=t,training_allowed=False,formal_rule_labels=False,online_allowed=False));used.add(vid);counts[split+':'+mech]+=1
            if len(used)>=per_group:break
    p=out/'templates.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected));result=dict(scope='VISUAL_MECHANISM_SAMPLE_NOT_METRIC_RULE_OR_CAUSAL_LABEL',source_hashes=g['source_hashes'],reference_sha256=file_sha(rp),templates_sha256=file_sha(p),source_images=len(seen),counts=dict(counts),candidate_images=dict(available),invalid_boxes=dict(bad),unique_images=len({r['template']['source']['image_file'] for r in selected}),rows=len(selected),training_allowed=False,formal_rule_labels=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--groups',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--per-group',type=int,default=6);a=p.parse_args();print(run(a.source,a.groups,a.output,a.per_group))
