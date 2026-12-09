#!/usr/bin/env python3
"""Map-independent raw factual evidence for the entire frozen requested roster.
Does not admit map-rejected scenes to FactualJoint or replace the accepted cache.
Actual sampled time, positions and recorded velocities; no resampling or hidden intent.
"""
import argparse,json,sys,math,tempfile,shutil
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import cache_metadata,file_sha
from rampd_core.datasets.split_manifest import stream_records,canonical_digest
from rampd_core.datasets.sampled_label_contract import first_sample_support

def observed(s):
    if s['valid'] is not True:return None
    z=[s.get(k) for k in ('x','y','vx','vy')]
    # A valid raw state with bad numeric values is an explicit error, not a negative.
    if any(v is None or not math.isfinite(v) for v in z):raise ValueError('invalid observed motion state')
    return z

def actor_targets(states,t):
    cur=states[0];f=states[1:];out=dict(first_sampled_displacement=None,terminal_recorded_speed_change=None,last_window_path_speed=None)
    if cur is None:return out
    v0=math.hypot(*cur[2:]);
    if v0<.3:
        q=first_sample_support([None if s is None else math.dist(s[:2],cur[:2])>=.5 for s in f]);out['first_sampled_displacement']=q
    if v0>=1 and len(t)>1:
        if f[-1] is not None:
            ve=math.hypot(*f[-1][2:]);out['terminal_recorded_speed_change']=dict(initial_mps=v0,terminal_mps=ve,delta_mps=ve-v0,drop_ge_1mps=ve<=v0-1)
        if len(f)>=6 and all(s is not None for s in f[-6:]):
            dt=t[-1]-t[-6];poly=sum(math.dist(a[:2],b[:2]) for a,b in zip(f[-6:],f[-5:]))/dt;ch=math.dist(f[-6][:2],f[-1][:2])/dt
            out['last_window_path_speed']=dict(initial_mps=v0,mean_path_mps=poly,mean_chord_mps=ch,drop_ge_1mps=poly<=v0-1,duration_s=dt)
    return out

def view(record,accepted,horizon=30):
    s=record['scene'];m=s['manifest'];k=m['current_time_index'];times=m['timestamps'];H=min(horizon,len(times)-k-1)
    if H<1 or s['map_context'] is not None or s['map_metadata'].get('scope')!='OFFLINE_FACTUAL_WITHOUT_MAP_NOT_SUPPORT' or m['position_reference']!='bounding_box_center':raise ValueError('mapfree raw clock/scope')
    t=times[k:k+H+1];
    if not all(math.isfinite(v) for v in t) or not all(b>a for a,b in zip(t,t[1:])):raise ValueError('raw time')
    tracks=[];ids=set()
    for a in s['tracks']:
        aid=str(a['track_id']);
        if aid in ids or len(a['states'])!=len(times):raise ValueError('raw track identity')
        ids.add(aid)
        if a['category']!='vehicle' or a['is_sdc']:continue
        states=[observed(v) for v in a['states'][k:k+H+1]]
        if states[0] is None:continue
        tracks.append(dict(actor_id=aid,state_xy_vxy=states,targets=actor_targets(states,t)))
    r=dict(schema='rampd.raw_motion_evidence.v1',scenario_id=m['scenario_id'],split=m['split'],source_digest=m['source_digest'],actual_times_s=t,horizon_knots=H,nominal_horizon_knots=horizon,cache_admitted=m['scenario_id'] in accepted,actors=tracks,geometry_known=False,training_allowed=False,online_allowed=False,formal_sc=False);r['digest']=canonical_digest(r);return r

def run(cache,out,**kwargs):
    manifest,meta,accepted=cache_metadata(cache);expected={r['scenario_id']:r for r in manifest['records']};seen=set();counts=Counter();out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent))
    try:
        p=tmp/'rows.jsonl'
        with p.open('x') as f:
            for rec in stream_records(manifest,factual_without_map=True,**kwargs):
                r=view(rec,accepted);sid=r['scenario_id'];e=expected[sid]
                if sid in seen or r['source_digest']!=e['record_sha256'] or r['split']!=e['split']:raise ValueError('raw roster identity')
                seen.add(sid);prefix=r['split']+(':'+'cache_admitted' if r['cache_admitted'] else ':not_cache_admitted');counts[prefix+':scenes']+=1
                for a in r['actors']:
                    counts[prefix+':actors']+=1
                    for k,v in a['targets'].items():counts[prefix+':'+k]+=v is not None
                f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        if seen!=set(expected):raise ValueError('incomplete requested raw motion roster')
        res=dict(scope='ALL_FROZEN_REQUESTED_RAW_VEHICLE_MOTION_REVIEW_NOT_MAP_ADMISSION',manifest_sha256=canonical_digest(manifest),cache_path=str(Path(cache).resolve()),cache_summary_sha256=file_sha(Path(cache)/'summary.json'),requested=len(expected),rows=len(seen),counts=dict(counts),rows_sha256=file_sha(p),training_allowed=False,geometry_known=False,online_allowed=False,formal_sc=False)
        (tmp/'summary.json').write_text(json.dumps(res,indent=2));tmp.rename(out);return res
    except BaseException:shutil.rmtree(tmp);raise

def compare_targets(x,y):
    """Discrete contract exact; only continuous scalar fields tolerate binary64
    accumulation differences across Python versions. Never relax a label threshold."""
    if not isinstance(x,dict) or set(x)!=set(y):raise ValueError('raw target mismatch')
    n=0;maximum=0.
    for k,v in y.items():
        a=x[k]
        if v is None or k=='first_sampled_displacement':
            if a!=v:raise ValueError('raw target mismatch')
            continue
        if not isinstance(a,dict) or set(a)!=set(v):raise ValueError('raw target mismatch')
        for j,w in v.items():
            z=a[j]
            if type(w) is bool:
                if type(z) is not bool or z!=w:raise ValueError('raw target mismatch')
            else:
                if type(z) not in (int,float) or not math.isfinite(z) or abs(z-w)>1e-10:raise ValueError('raw target mismatch')
                if z!=w:n+=1;maximum=max(maximum,abs(z-w))
    return n,maximum

def audit(d,*,cache=None):
    d=Path(d);s=json.loads((d/'summary.json').read_text());p=d/'rows.jsonl';seen=set();c=Counter();rounding=0;max_rounding=0.
    if s['scope']!='ALL_FROZEN_REQUESTED_RAW_VEHICLE_MOTION_REVIEW_NOT_MAP_ADMISSION' or any(s[k] is not False for k in ('training_allowed','geometry_known','online_allowed','formal_sc')) or file_sha(p)!=s['rows_sha256']:raise ValueError('raw motion receipt')
    expected=None
    if cache is not None:
        manifest,meta,accepted=cache_metadata(cache);expected={r['scenario_id']:r for r in manifest['records']}
        if s['manifest_sha256']!=canonical_digest(manifest) or s['cache_summary_sha256']!=file_sha(Path(cache)/'summary.json'):raise ValueError('raw evidence cache binding')
    for r in map(json.loads,p.open()):
        if r['scenario_id'] in seen or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or any(r[k] is not False for k in ('training_allowed','geometry_known','online_allowed','formal_sc')):raise ValueError('raw row identity')
        if expected is not None:
            e=expected.get(r['scenario_id'])
            if e is None or r['split']!=e['split'] or r['source_digest']!=e['record_sha256'] or r['cache_admitted']!=(r['scenario_id'] in accepted):raise ValueError('raw evidence roster binding')
        seen.add(r['scenario_id']);t=r['actual_times_s'];ids=set();prefix=r['split']+(':'+'cache_admitted' if r['cache_admitted'] else ':not_cache_admitted');c[prefix+':scenes']+=1
        if len(t)!=r['horizon_knots']+1 or not all(math.isfinite(v) for v in t) or not all(b>a for a,b in zip(t,t[1:])):raise ValueError('raw row time')
        for a in r['actors']:
            if a['actor_id'] in ids or len(a['state_xy_vxy'])!=len(t) or any(z is not None and (len(z)!=4 or not all(math.isfinite(v) for v in z)) for z in a['state_xy_vxy']):raise ValueError('raw target mismatch')
            n,err=compare_targets(a['targets'],actor_targets(a['state_xy_vxy'],t));rounding+=n;max_rounding=max(max_rounding,err)
            ids.add(a['actor_id']);c[prefix+':actors']+=1
            for k,v in a['targets'].items():c[prefix+':'+k]+=v is not None
    if (expected is not None and seen!=set(expected)) or len(seen)!=s['rows'] or s['requested']!=len(seen) or dict(c)!=s['counts']:raise ValueError('raw motion coverage mismatch')
    return dict(status='MATERIALIZED_RAW_STATE_TARGET_REPLAY_PASS',counts=dict(c),scenes=len(seen),numeric_rounding_fields=rounding,max_numeric_rounding_difference=max_rounding,continuous_recompute_atol=1e-10,training_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--output',type=Path);p.add_argument('--audit',type=Path);a=p.parse_args()
    if a.audit and not a.output:print(audit(a.audit,cache=a.cache))
    elif a.cache and a.output and not a.audit:print(run(a.cache,a.output))
    else:p.error('use --cache --output OR --audit')
