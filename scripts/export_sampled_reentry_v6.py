#!/usr/bin/env python3
"""Reuse already materialized occupancy, with actual sample clocks. Offline targets only."""
import argparse,json,sys,math
from collections import Counter
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.rolling_resource_history import ResourceHistory


def risk_rows(key,times,contact):
    if len(times)!=len(contact) or len(times)<2 or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('sample clock')
    # The state machine consumes sample INDEX, not a fictitious uniformly
    # resampled physical clock. Keep original actual timestamps in targets.
    mem=ResourceHistory.start(key,0,contact[0],step=1)
    for i in range(1,len(contact)):
        mem=mem.append(key,i,contact[i])
        if i==len(contact)-1 or not (contact[i-1] is True and contact[i] is False):continue
        z=mem.future_reentry_support(contact[i+1:]);allowed=z['first_reentry_allowed']
        yield dict(cutoff_index=i,cutoff_time_s=times[i],end_time_s=times[-1],first_reentry_allowed=allowed,first_reentry_allowed_mask=[j in allowed for j in range(len(times)-i)],reentry_allowed=z['reentry_allowed'],first_reentry_times_s=[None if j==0 else times[i+j] for j in allowed],horizon_steps=len(times)-i-1,history_state=mem.public_state(),history_is_offline_sampled_truth=True)


def run(sources,out,carla_sources=()):
    if not sources and not carla_sources:raise ValueError("at least one source required")
    out=Path(out);out.mkdir(parents=True,exist_ok=False);counts=Counter();seen=set();refs=[];p=out/'rows.jsonl'
    with p.open('x') as f:
        for d in map(Path,sources):
            s=json.loads((d/'summary.json').read_text());src=d/'geometry_signal.jsonl';h=file_sha(src)
            if h!=s['output_sha256'][src.name] or s.get('raw_source_replayed') is not True:raise ValueError('source receipt')
            refs.append(dict(path=str(src.resolve()),sha256=h,summary_sha256=file_sha(d/'summary.json')))
            for line in src.open():
                r=json.loads(line);digest=r['digest'];base={k:v for k,v in r.items() if k!='digest'};sid=r['scenario_id'];split=r['split']
                if canonical_digest(base)!=digest or sid in seen:raise ValueError('source row identity')
                seen.add(sid);counts[split+':scenes']+=1
                if r['resource_id'] is None:continue
                times=r['sample_times'];counts[split+':resource_scenes']+=1;actors=set()
                for a in r['occupancy']:
                    aid=a['actor_id'];key=(sid,str(aid),str(r['resource_id']))
                    if aid in actors:raise ValueError('duplicate actor')
                    actors.add(aid);counts[split+':actor_traces']+=1
                    for target in risk_rows(key,times,a['sampled_contact']):
                        status='positive' if target['reentry_allowed']==[True] else 'negative_within_horizon' if target['reentry_allowed']==[False] else 'ambiguous'
                        row=dict(scenario_id=sid,split=split,actor_id=aid,resource_id=r['resource_id'],source_digest=r['source_digest'],geometry_row_digest=digest,source_path=str(src.resolve()),source_sha256=h,**target,scope='OFFLINE_LOGGED_SAMPLED_REENTRY_NOT_ONLINE_HISTORY_OR_CONTINUOUS_CLEARANCE',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n');counts[split+':'+status]+=1
            if file_sha(src)!=h:raise ValueError('source changed')
        for d in map(Path,carla_sources):
            s=json.loads((d/'summary.json').read_text());src=d/'rows.jsonl';h=file_sha(src)
            if h!=s['rows_sha256'] or s['continuous_labels']!=0 or s['training_allowed'] is not False:raise ValueError('CARLA sample receipt')
            refs.append(dict(path=str(src.resolve()),sha256=h,summary_sha256=file_sha(d/'summary.json')))
            from rampd_core.learning.resource_sequence_contract import sequence_receipt
            for line in src.open():
                r=json.loads(line);key=(r['family']+':'+r['arm'],r['actor'],r['resource']);digest=r['digest'];b=r['sampled_occupancy'];times=r['clock']
                if canonical_digest({k:v for k,v in r.items() if k!='digest'})!=digest or r['source_sha256']!=s['source_sha256'] or r['events']!=sequence_receipt(b) or r['training_allowed'] is not False or key in seen or r['continuous_occupancy'] is not None:raise ValueError('CARLA sample binding')
                if any(abs(y-x-.1)>1e-5 for x,y in zip(times,times[1:])):raise ValueError('CARLA clock')
                seen.add(key);counts['evaluation_only:actor_traces']+=1
                for target in risk_rows(key,times,b):
                    status='positive' if target['reentry_allowed']==[True] else 'negative_within_horizon' if target['reentry_allowed']==[False] else 'ambiguous'
                    row=dict(split='evaluation_only',family=r['family'],arm=r['arm'],actor_id=r['actor'],resource_id=r['resource'],source_digest=r['source_sha256'],geometry_row_digest=digest,source_path=str(src.resolve()),source_sha256=h,**target,scope='OFFLINE_CARLA_SAMPLED_REENTRY_NOT_ONLINE_HISTORY_OR_CONTINUOUS_CLEARANCE',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n');counts['evaluation_only:'+status]+=1
            if file_sha(src)!=h:raise ValueError('CARLA source changed')
    result=dict(scope='REUSE_EXISTING_LOGGED_SAMPLED_OCCUPANCY_NO_NEW_SIMULATION',counts=dict(counts),sources=refs,files={p.name:file_sha(p)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,nargs='+',default=[]);p.add_argument('--carla-sampled',type=Path,nargs='+',default=[]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.geometry,a.output,a.carla_sampled),indent=2))
