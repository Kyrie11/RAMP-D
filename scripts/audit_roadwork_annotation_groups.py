#!/usr/bin/env python3
"""Official GPS split inventory, with distinct source-video grouping diagnostics.
Do not infer rule effectiveness, timestamps, or physical support from images.
"""
import argparse,json,hashlib,math
from collections import Counter
from pathlib import Path
from audit_roadwork import locate,reader,index,unique,unique_ids

def run(root):
    path=locate(root,('annotations','scene/annotations'),('annotations.zip',));results={};groups={}
    with reader(path) as z:
        idx=index(z)
        for sp in ('train','val'):
            raw=z.read(unique(idx,f'instances_{sp}_gps_split.json'));d=json.loads(raw);images=unique_ids(d['images'],'id');anns=unique_ids(d['annotations'],'id');cats=unique_ids(d['categories'],'id');names=set();videos=set();seqs=set();unbound=0;tags=Counter();texts=Counter();arrows=Counter();categories=Counter();unusable=0;occluded=Counter();image_group={}
            for im in images.values():
                name=im['file_name'];v=im.get('video_info') or {};vid=v.get('vid_id');seq=v.get('seq_id')
                if name in names:raise ValueError('duplicate filename')
                names.add(name)
                if vid and seq is not None:videos.add(vid);seqs.add((vid,seq));image_group[name]=vid
                else:unbound+=1
                for tag in (im.get('scene_level_tags') or {}).get('travel_alteration',[]):tags[tag]+=1
            for a in anns.values():
                im=images[a['image_id']];cat=cats[a['category_id']]['name'];categories[cat]+=1;x,y,w,h=a['bbox'];attr=a.get('attributes') or {}
                if not all(math.isfinite(q) for q in (x,y,w,h)) or min(w,h)<0:raise ValueError('bbox')
                if not (w>0 and h>0 and x>=0 and y>=0 and x+w<=im['width']+1e-6 and y+h<=im['height']+1e-6):unusable+=1
                text=attr.get('sign_text') or attr.get('Text');
                if text:texts[str(text).strip().upper()]+=1
                if 'State' in attr:arrows[str(attr['State'])]+=1
                if attr.get('occluded') is True or attr.get('text_occluded') is True:occluded[cat]+=1
            results[sp]=dict(images=len(images),annotations=len(anns),annotation_sha256=hashlib.sha256(raw).hexdigest(),categories=dict(categories),unusable_bbox=unusable,travel_alterations=dict(tags),top_sign_text=texts.most_common(40),arrow_states=dict(arrows),occluded=dict(occluded),source_videos=len(videos),source_sequences=len(seqs),unbound_images=unbound)
            groups[sp]=(names,videos,seqs,image_group)
    a,b=groups['train'],groups['val'];shared=a[1]&b[1];overlap=a[0]&b[0]
    if overlap:raise ValueError('exact image split overlap')
    return dict(status='ANNOTATION_REVIEW_ONLY',scope='GPS_SPLIT_NOT_TEMPORAL_INDEPENDENCE',splits=results,exact_image_overlap=len(overlap),shared_video_ids=len(shared),shared_video_sequence_ids=len(a[2]&b[2]),strict_video_holdout_candidates={sp:sum(v not in shared for v in groups[sp][3].values()) for sp in groups},image_mask_alignment_checked=False,training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.root);a.output.write_text(json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False));print(r)
