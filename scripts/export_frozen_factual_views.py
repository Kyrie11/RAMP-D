#!/usr/bin/env python3
"""Full accepted-roster label materialization, no roster expansion or new model rights.
Raw records are streamed and matched before atomic publication. Target-only views
must never be fed back as public model inputs. Existing factual cache is reused.
"""
import argparse,json,sys,tempfile,shutil,math
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import load_indexed_cache,cache_metadata,file_sha
from rampd_core.datasets.split_manifest import stream_records,canonical_digest
from rampd_core.datasets.feature_contract import build_features
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_event_views import start_support,speed_views
from rampd_core.scoped_factual_labels import state
from audit_factual_raw_event_parity import compare
from export_raw_motion_evidence import actor_targets
import torch


def views(row,record):
    q=compare(row,record)
    if q['issues']:raise ValueError(f"raw/cache discrepancies {q['scenario_id']}: {q['issues'][:3]}")
    actual=row['targets']['actual_dt'];m=record['scene']['manifest'];k=m['current_time_index'];tracks={str(x['track_id']):x for x in record['scene']['tracks']};actors=[]
    times=m['timestamps'][k:k+len(actual)+1]
    for j,aid in enumerate(row['actor_ids'][1:],1):
        tr=tracks[str(aid)]
        if tr['category']!='vehicle':continue
        states=[state(z) for z in tr['states'][k:k+len(actual)+1]]
        targets=actor_targets([None if z is None else z[:2]+z[3:5] for z in states],times)
        start=targets['first_sampled_displacement'];direct=targets['terminal_recorded_speed_change'];path=targets['last_window_path_speed']
        if start is not None:start=dict(allowed=start['allowed'],informative=not all(start['allowed']))
        if path is not None:path=dict(path,legacy_chord_drop_ge_1mps=path['mean_chord_mps']<=path['initial_mps']-1)
        if any(z is not None for z in (start,direct,path)):actors.append(dict(actor_id=aid,first_sampled_displacement=start,terminal_recorded_speed_change=direct,last_window_path_speed=path))
    return dict(schema='rampd.factual_event_views.v1',scenario_id=row['scenario_id'],split=row['split'],source_digest=row['source_digest'],cache_row_digest=canonical_digest(row),decision_time_s=row['context']['decision_time_s'],actual_dt=actual,query_dt=row['inputs']['forecast_dt'],actors=actors,numeric_target_source='RAW_OBSERVED_BINARY64',representation_differences=q['representation_differences'],scope='OBSERVED_SAMPLED_VEHICLE_MOTION_NOT_INTENT_OR_COUNTERFACTUAL',auxiliary_training_allowed=False,online_allowed=False),q['counts']


# Historical byte replay only. Do not use this for new production.
def legacy_views(row,record):
    q=compare(row,record,legacy=True)
    if q['issues']:raise ValueError(f"raw/cache discrepancies {q['scenario_id']}: {q['issues'][:3]}")
    b=collate([row]);i,y,v=b['inputs'],b['target'],b['valid'];a,c=start_support(i,y,v)
    actual=row['targets']['actual_dt'];s=speed_views(i,y,v,torch.tensor([actual],dtype=y.dtype)) if len(actual)>=6 else None
    m=record['scene']['manifest'];k=m['current_time_index'];tracks={str(x['track_id']):x for x in record['scene']['tracks']};actors=[]
    for j,aid in enumerate(row['actor_ids'][1:],1):
        tr=tracks[str(aid)];cur=state(tr['states'][k]);future=[state(z) for z in tr['states'][k+1:k+len(actual)+1]]
        direct=None;path=None;start=None
        if bool(c[0,j]):start=dict(allowed=a[0,j].tolist(),informative=not bool(a[0,j].all()))
        if tr['category']=='vehicle' and math.hypot(*cur[3:5])>=1 and future[-1] is not None:
            v0=math.hypot(*cur[3:5]);ve=math.hypot(*future[-1][3:5]);direct=dict(initial_mps=v0,terminal_mps=ve,delta_mps=ve-v0,drop_ge_1mps=ve<=v0-1)
        if s is not None and bool(s['mask'][0,j]):
            path=dict(initial_mps=float(s['initial'][0,j]),mean_path_mps=float(s['polyline'][0,j]),mean_chord_mps=float(s['chord'][0,j]),drop_ge_1mps=bool(s['polyline_drop'][0,j]),legacy_chord_drop_ge_1mps=bool(s['chord_drop'][0,j]),duration_s=actual[-1]-actual[-6])
        if any(z is not None for z in (start,direct,path)):actors.append(dict(actor_id=aid,first_sampled_displacement=start,terminal_recorded_speed_change=direct,last_window_path_speed=path))
    return dict(schema='rampd.factual_event_views.v1',scenario_id=row['scenario_id'],split=row['split'],source_digest=row['source_digest'],cache_row_digest=canonical_digest(row),decision_time_s=row['context']['decision_time_s'],actual_dt=actual,query_dt=row['inputs']['forecast_dt'],actors=actors,scope='OBSERVED_SAMPLED_VEHICLE_MOTION_NOT_INTENT_OR_COUNTERFACTUAL',auxiliary_training_allowed=False,online_allowed=False),q['counts']


def run(cache,out,*,legacy=False,**stream_kwargs):
    cache=Path(cache).resolve();out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    m,meta,accepted=cache_metadata(cache);indexed,_=load_indexed_cache(cache)
    lookup={z['scenario_id']:(split,j) for split,rs in indexed.items() for j,z in enumerate(rs.identities())}
    if set(lookup)!=set(accepted):raise ValueError('roster mismatch')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));seen=set();counts=Counter();split_counts=Counter()
    try:
        with (tmp/'training.jsonl').open('x') as tr,(tmp/'validation.jsonl').open('x') as va:
            for record in stream_records(m,selected_ids=set(lookup),**stream_kwargs):
                sid=record['scene']['manifest']['scenario_id'];split,j=lookup[sid];row=indexed[split][j]
                # Replay complete feature construction, including Ego query, history,
                # geometry and masks, not only the selected motion event.
                replay=build_features(record,**meta['settings']);replay['training_allowed']=split=='training'
                if canonical_digest(replay)!=canonical_digest(row):raise ValueError('full feature replay mismatch: '+sid)
                if sid in seen:raise ValueError('duplicate source scene')
                seen.add(sid);view,c=(legacy_views if legacy else views)(row,record);counts.update(c);split_counts[split]+=1
                (tr if split=='training' else va).write(json.dumps(view,separators=(',',':'),allow_nan=False)+'\n')
        if seen!=set(lookup):raise ValueError('incomplete raw replay')
        result=dict(schema='rampd.frozen_factual_views_release.v1',scope='ALL_ACCEPTED_EXISTING_ROSTER_NOT_ALL_WOMD',cache_path=str(cache),cache_summary_sha256=file_sha(cache/'summary.json'),cache_manifest_sha256=meta['manifest_sha256'],source_files=meta['files'],requested=len(m['records']),accepted=len(seen),rejected=meta['rejected'],split_counts=dict(split_counts),raw_replay_counts=dict(counts),numeric_target_source='RAW_OBSERVED_BINARY64',files={s:file_sha(tmp/f'{s}.jsonl') for s in indexed},factual_joint_existing_training_rights_unchanged=True,auxiliary_training_allowed=False,planning_value_established=False,formal_sc=False)
        if legacy:result.pop('numeric_target_source')
        (tmp/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));tmp.rename(out);return result
    except BaseException:
        shutil.rmtree(tmp);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);print(run(a.cache,a.output))
