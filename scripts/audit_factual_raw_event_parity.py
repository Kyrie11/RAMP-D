#!/usr/bin/env python3
"""Compare raw WOMD and cached motion-event semantics for matched actor IDs,
cutoffs and horizons. Direct sampled speed is a distinct target, not secant truth.
No labels are generated for actors dropped by the original cache.
"""
import argparse,json,sys,math,random
from pathlib import Path
from collections import Counter
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import iter_cache_rows,cache_metadata,file_sha
from rampd_core.datasets.split_manifest import stream_records
from rampd_core.datasets.collate import collate
from rampd_core.datasets.feature_contract import CATEGORIES
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.learning.factual_event_views import start_support,speed_views
from rampd_core.scoped_factual_labels import state


def compare(row,record,*,legacy=False):
    m=record['scene']['manifest'];k=m['current_time_index'];t=m['timestamps'];h=len(row['targets']['xy'][0]);
    if (m['scenario_id'],m['source_digest'],m['split'])!=(row['scenario_id'],row['source_digest'],row['split']) or abs(t[k]-row['context']['decision_time_s'])>1e-8 or len(t)<k+h+1:raise ValueError('scene/cutoff/horizon mismatch')
    actual=np.array(t[k+1:k+h+1])-t[k]
    if 'actual_dt' not in row['targets'] or not np.allclose(actual,row['targets']['actual_dt'],atol=1e-8,rtol=0):raise ValueError('actual sample clock mismatch')
    tracks={str(a['track_id']):a for a in record['scene']['tracks']};b=collate([row]);a,c=start_support(b['inputs'],b['target'],b['valid']);s=speed_views(b['inputs'],b['target'],b['valid'],torch.tensor(actual[None],dtype=b['target'].dtype));counts=Counter();issues=[];samples=[];representation=[]
    for j,actor in enumerate(row['actor_ids'][1:],1):
        z=tracks[str(actor)];cur=state(z['states'][k]);future=[state(v) for v in z['states'][k+1:k+h+1]];v=[x is not None for x in future];
        if cur is None or v!=row['targets']['valid'][j]:raise ValueError('raw/cached validity mismatch')
        # Audit all categories before selecting vehicles; previous implementation
        # silently skipped raw nonvehicles mapped to vehicle by a bad cache.
        expected_cat=CATEGORIES.index(z['category']) if z['category'] in CATEGORIES else len(CATEGORIES)-1
        cached_cat=b['inputs']['category'][0,j].tolist();expected=[float(i==expected_cat) for i in range(len(CATEGORIES))]
        if cached_cat!=expected:issues.append(dict(actor_id=actor,kind='category_mismatch',raw=z['category'],cached=cached_cat));continue
        # Independently reconstruct local coordinates and current speed from raw
        # records. Use a numerical representation tolerance, NOT a relaxed event threshold.
        ex,ey=row['frame']['origin'];yaw=row['frame']['yaw'];cs,sn=math.cos(yaw),math.sin(yaw)
        xy=lambda p:np.array([cs*(p[0]-ex)+sn*(p[1]-ey),-sn*(p[0]-ex)+cs*(p[1]-ey)])
        hrow=np.asarray(row['inputs']['history'][j][-1]);error=float(np.max(np.abs(xy(cur)-hrow[:2])))
        verr=abs(math.hypot(*cur[3:5])-np.linalg.norm(hrow[4:6]))
        future_error=max([float(np.max(np.abs(xy(p)-q))) for p,q in zip(future,row['targets']['xy'][j]) if p is not None]+[0.])
        counts['coordinate_rows_checked']+=1
        if max(error,verr,future_error)>2e-4:issues.append(dict(actor_id=actor,kind='coordinate_or_speed_mismatch',current_error_m=error,future_error_m=future_error,speed_error_mps=float(verr)));continue
        if z['category']!='vehicle':continue
        counts['vehicles']+=1;v0=math.hypot(*cur[3:5]);low=v0<.3
        # The cache stores binary64 local coordinates, but collate narrows them
        # to float32. A hard threshold is not invariant to this narrowing.
        # Only classify a flip as representational after reconstructing every
        # observed coordinate and velocity from the raw record (no 0.5m slack).
        hv=np.array([cs*cur[3]+sn*cur[4],-sn*cur[3]+cs*cur[4]])
        def exact_local():return (np.array_equal(xy(cur),hrow[:2]) and np.array_equal(hv,hrow[4:6]) and
                     all(np.array_equal(xy(p),q) for p,q in zip(future,row['targets']['xy'][j]) if p is not None))
        cached_low=bool(c[0,j]);cached_speed=float(b['inputs']['history'][0,j,-1,4:6].norm())
        def note(kind, **kw):
            if legacy or not exact_local():
                issues.append(dict(actor_id=actor,kind=kind,**kw));return
            counts['representation:'+kind]+=1
            representation.append(dict(actor_id=actor,kind=kind,**kw))
        if low!=cached_low:
            note('initial_speed_cohort_threshold',raw_speed=v0,cached_speed=cached_speed)
            if legacy:continue
        if not legacy and (v0>=1)!=(cached_speed>=1):
            note('path_speed_cohort_threshold',raw_speed=v0,cached_speed=cached_speed)
        if low:
            counts['start_cohort']+=1;d=[None if x is None else math.dist(cur[:2],x[:2]) for x in future];q=first_sample_support([None if x is None else x>=.5 for x in d])['allowed']
            if q!=a[0,j].tolist():
                dist=(b['target'][0,j]-b['inputs']['history'][0,j,-1,:2]).norm(dim=-1).tolist()
                flips=[dict(knot=i+1,raw_m=x,cached_m=dist[i]) for i,x in enumerate(d) if x is not None and (x>=.5)!=(dist[i]>=.5)]
                # Require the support to be exactly explained by these observed
                # per-knot classifications, including every missing knot.
                replay=first_sample_support([None if x is None else dist[i]>=.5 for i,x in enumerate(d)])['allowed']
                info=dict(raw=q,cached=a[0,j].tolist(),flips=flips,min_distance_to_threshold_m=min([abs(x-.5) for x in d if x is not None]+[1e9]))
                if flips and replay==a[0,j].tolist():note('start_support_mismatch',**info)
                else:issues.append(dict(actor_id=actor,kind='start_support_mismatch',**info))
            else:counts['start_support_exact_match']+=1
        if not legacy and v0>=1 and len(future)>=6 and all(p is not None for p in future[-6:]) and bool(s['mask'][0,j]):
            dt=t[k+h]-t[k+h-5];poly=sum(math.dist(x[:2],y[:2]) for x,y in zip(future[-6:],future[-5:]))/dt
            chord=math.dist(future[-6][:2],future[-1][:2])/dt
            for key,value in (('polyline',poly),('chord',chord)):
                if (value<=v0-1)!=bool(s[key+'_drop'][0,j]):
                    note('path_'+key+'_threshold',raw_mps=value,cached_mps=float(s[key][0,j]),raw_initial_mps=v0,cached_initial_mps=cached_speed)
        if v0>=1 and future[-1] is not None and bool(s['mask'][0,j]):
            counts['speed_comparable']+=1;end=math.hypot(*future[-1][3:5]);direct=end<=v0-1;chord=bool(s['chord_drop'][0,j]);poly=bool(s['polyline_drop'][0,j]);counts['raw_velocity_vs_chord_disagree']+=direct!=chord;counts['raw_velocity_vs_polyline_disagree']+=direct!=poly
            if direct!=chord or direct!=poly:samples.append(dict(actor_id=actor,raw_terminal_speed_mps=end,initial_speed_mps=v0,chord_speed_mps=float(s['chord'][0,j]),polyline_speed_mps=float(s['polyline'][0,j]),direct_drop=direct,chord_drop=chord,polyline_drop=poly))
    return dict(scenario_id=row['scenario_id'],split=row['split'],counts=dict(counts),issues=issues,representation_differences=representation,speed_definition_disagreements=samples)


def run(cache,out,per_split=15,seed=811,**stream_kwargs):
    if per_split<1:raise ValueError('positive replay size')
    manifest,summary,accepted=cache_metadata(cache);rng=random.Random(seed);selected=set()
    for split in ('training','validation'):
        ids=sorted(x for x,v in accepted.items() if v['split']==split);selected.update(rng.sample(ids,min(per_split,len(ids))))
    cached={r['scenario_id']:r for _,r in iter_cache_rows(cache) if r['scenario_id'] in selected}
    rows=[compare(cached[r['scene']['manifest']['scenario_id']],r) for r in stream_records(manifest,selected_ids=selected,**stream_kwargs)]
    if len(rows)!=len(selected) or {r['scenario_id'] for r in rows}!=selected:raise ValueError('raw replay roster')
    counts=Counter();issues=0
    for r in rows:counts.update(r['counts']);issues+=len(r['issues'])
    result=dict(scope='MATCHED_RAW_CACHE_SAMPLED_EVENT_REVIEW_NOT_INTENT',scenes=len(rows),seed=seed,counts=dict(counts),start_threshold_or_support_mismatches=issues,status='SAMPLED_START_REPLAY_MATCH' if not issues else 'REVIEW_START_THRESHOLD_OR_MASK',cache_summary_sha256=file_sha(cache/'summary.json'),training_allowed=False,formal_sc=False)
    out.mkdir(parents=True,exist_ok=False);(out/'rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False));(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--per-split',type=int,default=15);p.add_argument('--seed',type=int,default=811);a=p.parse_args();print(run(a.cache,a.output,a.per_split,a.seed))
