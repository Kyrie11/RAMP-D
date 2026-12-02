#!/usr/bin/env python3
"""Bounded raw WOMD replay; compare all exported semantic rows, then independently
recompute sampled displacement and polygon contact via a second geometry path.
Not a formal continuous certificate or training authorization.
"""
import argparse,json,math,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from verify_response_contract_sample import run as verify
from rampd_core.datasets.split_manifest import stream_records,validate_manifest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.response_evidence import replay_cutoffs
from rampd_core.datasets.response_path import rows_v3
from rampd_core.datasets.response_clock import window_clock
from rampd_core.datasets.derived_supervision import raw_geometry_labels


def independent_geometry(raw,replay):
    from shapely.geometry import Polygon,box
    from shapely.affinity import rotate,translate
    scene=replay['scene'];k=scene['manifest']['current_time_index'];H=len(raw['sample_times']);tracks={str(t['track_id']):t['states'] for t in scene['tracks']}
    if raw['resource_id'] is None:
        if raw['occupancy']:raise ValueError('no resource with occupancy rows')
        return 0
    poly=Polygon(raw['resource_polygon']);n=0
    if not poly.is_valid or poly.area<=0:raise ValueError('resource polygon')
    if {a['actor_id'] for a in raw['occupancy']}!={a for a,v in tracks.items() if v[k]['valid']}:raise ValueError('actor roster')
    for row in raw['occupancy']:
        for state,observed in zip(tracks[row['actor_id']][k:k+H],row['sampled_contact']):
            if not state['valid'] or any(state.get(z) is None or not math.isfinite(state[z]) for z in ('x','y','heading','length','width')) or min(state['length'],state['width'])<=0:truth=None
            else:
                l,w=state['length']/2,state['width']/2;b=translate(rotate(box(-l,-w,l,w),state['heading'],origin=(0,0),use_radians=True),state['x'],state['y']);truth=bool(poly.intersects(b))
            if observed is not truth:raise ValueError('independent sampled contact mismatch: '+str((raw['scenario_id'],row['actor_id'],k,n)))
            n+=1
    return n


def independent_leader_paths(row,tracks,k):
    """Recompute projection from independently rotated corners, not the
    analytic half-extent expression used by V3. Flag near-threshold cases
    for review instead of silently replacing recorded labels."""
    from shapely.geometry import box
    from shapely.affinity import rotate,translate
    def valid(s):return s.get('valid') is True and all(type(s.get(z)) in (int,float) and math.isfinite(s[z]) for z in ('x','y','heading','length','width')) and min(s['length'],s['width'])>0
    def poly(s):return translate(rotate(box(-s['length']/2,-s['width']/2,s['length']/2,s['width']/2),s['heading'],origin=(0,0),use_radians=True),s['x'],s['y'])
    anchor=tracks[row['actor_id']][k];counts=Counter()
    if not valid(anchor):
        for path in row['offline_reference']['leader_paths']:
            if any(v is not None for v in path['samples']):raise ValueError('invalid response reference marked known')
            counts['leader_samples_checked']+=len(path['samples'])
            counts['leader_unknown_reference_samples']+=len(path['samples'])
        return counts
    c,si=math.cos(anchor['heading']),math.sin(anchor['heading']);origin=(anchor['x'],anchor['y'])
    def proj(s):
        xy=list(poly(s).exterior.coords)[:-1];along=[(x-origin[0])*c+(y-origin[1])*si for x,y in xy];lat=[-(x-origin[0])*si+(y-origin[1])*c for x,y in xy];return min(along),max(along),min(lat),max(lat)
    a=proj(anchor)
    for q,path in zip(row['inputs']['leader_candidates'],row['offline_reference']['leader_paths']):
        if q['actor_id']!=path['actor_id']:raise ValueError('leader identity')
        ss=tracks[q['actor_id']];base=proj(ss[k])[0]-a[1] if valid(ss[k]) else None
        if (base is None)!=(q['projected_gap_m'] is None) or base is not None and not math.isclose(base,q['projected_gap_m'],rel_tol=0,abs_tol=1e-7):raise ValueError('independent anchor gap mismatch')
        for j,v in enumerate(path['samples']):
            st=ss[k+j];counts['leader_samples_checked']+=1
            if not valid(st):
                if v is not None:raise ValueError('invalid leader state marked known')
                continue
            if v is None:raise ValueError('valid leader sample lost')
            b=proj(st);gap=b[0]-a[1];opening=gap-base if base is not None else None
            if not math.isclose(gap,v['gap_m'],rel_tol=0,abs_tol=1e-7) or (opening is None)!=(v['opening_m'] is None) or opening is not None and not math.isclose(opening,v['opening_m'],rel_tol=0,abs_tol=1e-7):raise ValueError('independent leader projection mismatch')
            along=(st['x']-origin[0])*c+(st['y']-origin[1])*si;overlap=min(a[3],b[3])-max(a[2],b[2]);heading=math.cos(st['heading']-anchor['heading'])-math.cos(math.radians(25));related=along>0 and overlap>=0 and heading>=0
            if min(abs(along),abs(overlap),abs(heading),abs(opening-.5) if opening is not None else math.inf)<1e-7:
                counts['leader_boundary_sensitive_samples']+=1;continue
            if related!=v['related'] or v['opening_proxy'] is not (opening>=.5 if related and opening is not None else None):raise ValueError('independent leader relationship mismatch')
    return counts


def run(manifest,root,stride):
    verified=verify(root);s=json.loads((root/'summary.json').read_text());m=json.loads(manifest.read_text());validate_manifest(m)
    if s['manifest_sha256']!=file_sha(manifest):raise ValueError('manifest changed')
    ids=set(s['scene_ids']);counts=Counter();seen=set()
    if not 1<=len(ids)<=300 or stride<1:raise ValueError('bounded replay only')
    clock={(r['scenario_id'],r['anchor_index']):r for r in map(json.loads,(root/'clock_review.jsonl').open())}
    responses={(r['scenario_id'],r['replay_cutoff_index'],r['actor_id']):r for r in map(json.loads,(root/'response_v3.jsonl').open())}
    geos={}
    # Geometry uses time for success and integer index for failure.
    for r in map(json.loads,(root/'geometry_review.jsonl').open()):
        if 'error' in r:key=(r['scenario_id'],r['cutoff'])
        else:
            raw=r['raw'];key=next(k for k,c in clock.items() if k[0]==raw['scenario_id'] and c['sample_times'][0]==raw['cutoff'])
        if key in geos:raise ValueError('duplicate raw geometry')
        geos[key]=r
    for record in stream_records(m,selected_ids=ids):
        sid=record['scene']['manifest']['scenario_id'];seen.add(sid)
        for replay in replay_cutoffs(record,stride=stride):
            rm=replay['scene']['manifest'];k=rm['current_time_index'];times=rm['timestamps'];key=(sid,k);q=window_clock(times,k);old=clock.pop(key)
            if old!=dict(scenario_id=sid,split=rm['split'],source_digest=rm['source_digest'],sample_times=times[k:k+31],**q):raise ValueError('raw clock mismatch')
            counts['anchors']+=1
            if not q['accepted']:continue
            g=geos.pop(key)
            try:raw=raw_geometry_labels(replay)
            except ValueError as e:
                if g.get('error')!=str(e):raise ValueError('raw geometry rejection changed') from e
                counts['geometry_rejected']+=1
            else:
                # JSON tuples become lists in the archived file.
                if json.loads(json.dumps(raw))!=g.get('raw'):raise ValueError('raw geometry replay mismatch')
                counts['sampled_contacts_checked']+=independent_geometry(raw,replay)
            tracks={str(t['track_id']):t['states'] for t in replay['scene']['tracks']}
            for r in rows_v3(replay):
                if json.loads(json.dumps(r))!=responses.pop((*key,r['actor_id'])):raise ValueError('raw response replay mismatch')
                ss=tracks[r['actor_id']];a=ss[k];ds=[math.dist((a['x'],a['y']),(x['x'],x['y'])) if x['valid'] and all(x.get(z) is not None and math.isfinite(x[z]) for z in ('x','y')) else None for x in ss[k+1:k+31]]
                for x,y in zip(ds,r['offline_reference']['displacement_distances_m']):
                    if (x is None)!=(y is None) or x is not None and (not math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12) or (x>=.5)!=(y>=.5)):raise ValueError('independent displacement mismatch')
                counts['response_rows']+=1;counts.update(independent_leader_paths(r,tracks,k))
                target=r['offline_reference']['targets']['first_sampled_start']['allowed'];sp=r['split'];counts[sp+'/exact_first_bin']+=int(sum(target)==1);counts[sp+'/horizon_known']+=int(not (target[0] and any(target[1:])));counts[sp+'/horizon_ambiguous']+=int(target[0] and any(target[1:]));counts[sp+'/uninformative']+=int(all(target));counts[sp+'/missing_state_samples']+=sum(x is None for x in ds)
    if seen!=ids or clock or responses or geos:raise ValueError('raw replay incomplete')
    return dict(status='BOUNDED_RAW_REPLAY_PASS_NOT_TRAINING_AUTHORIZATION',counts=dict(counts),scenes=len(ids),export_consistency=verified['status'],training_allowed=False,formal_sc=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--sample-dir',type=Path,required=True);p.add_argument('--stride',type=int,default=10);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.manifest,a.sample_dir,a.stride)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(r)
