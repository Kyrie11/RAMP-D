#!/usr/bin/env python3
"""Re-open a completed ray batch, replay raw bytes, and collect review reports.
No CARLA calls or source mutation. Never select only positive-return cases.
"""
import argparse,json,sys,shutil
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from produce_dynamic_ray_coverage import verify_roster,verify_capture,coverage,sha,dump
from rampd_core.datasets.split_manifest import canonical_digest
from report_model_independent_release import sample_file,plot_sample
from audit_model_independent_round import dynamic_stats
from export_dynamic_ray_views import run as export
from collections import Counter,defaultdict


def write_observation_references(source,out,verified):
    """Bind an existing sampled count to strictly earlier raw LiDAR frames.
    This is an index of existing evidence, NOT a detector target or permission.
    Arm/family, file names, target identity/pose and current semantic hits
    are bookkeeping/teacher metadata, never public history features.
    """
    counts=Counter();p=out/'observation_references.jsonl'
    with p.open('x') as f:
        for case,rows,_,family in verified:
            d=source/case['case_id'];arms=defaultdict(list);summary_sha=sha(d/'summary.json')
            for r in rows:arms[r['arm']].append(r)
            for arm,rr in arms.items():
                prior=[]
                for j,r in enumerate(rr):
                    t=r['time_s'];count=r['target_hit_count']
                    if r['step']!=j or r['family']!=family or not r['snapshot_verified_triplet'] or type(count) is not int or count<0 or r['target_positive_hit']!=(True if count>0 else None) or any(r[k] is not None for k in ('detection','occlusion','free_space','awareness')):raise ValueError('observation evidence scope')
                    if prior and not prior[-1]['time_s']<t:raise ValueError('observation history cutoff')
                    record=dict(split=case['split'],site_family=r['site_family'],family=family,arm=arm,step=j,target_row_digest=r['digest'],source_summary_sha256=summary_sha,source_path=str(d.resolve()),history_cutoff_s=prior[-1]['time_s'] if prior else None,target_time_s=t,public_raw_history=list(prior),target_hit_count=count,target_positive_hit=r['target_positive_hit'],detection=None,occlusion=None,free_space=None,awareness=None,training_allowed=False,online_allowed=False,formal_sc=False)
                    record['digest']=canonical_digest(record);f.write(json.dumps(record,allow_nan=False)+'\n');counts[case['split']+':measurements']+=1;counts[case['split']+':earlier_history']+=bool(prior);counts[case['split']+':zero_count']+=count==0
                    prior.append(dict(frame=r['frame'],time_s=t,file=f"raw_{r['frame']}.bin",sha256=r['raw_sha256'],sensor_transform=r['raw_sensor_transform']))
    result=dict(scope='EXISTING_RAW_RETURN_TARGET_REFERENCES_NOT_DETECTION_OR_TARGET_ASSOCIATION',files={p.name:sha(p)},counts=dict(counts),training_allowed=False,online_allowed=False,formal_sc=False);dump(out/'observation_references_summary.json',result);return result


def run(source,out):
    source,out=map(Path,(source,out));sp=source/'survey.json';roster=json.loads((source/'roster.json').read_text());survey=json.loads(sp.read_text());verify_roster(sp,roster)
    ledger=source/'admission.jsonl';records=list(map(json.loads,ledger.open()));cases=roster['cases']
    if len(records)!=len(cases) or any(any(rec.get(k)!=v for k,v in case.items()) for rec,case in zip(records,cases)):
        raise ValueError('incomplete/reordered ledger; preserve partial capture, do not infer unrecorded statuses')
    verified=[];seen=set();paths=[]
    allowed={'C1_REPLAY_PASS','C1_REPLAY_FAILED','CAPTURE_FAILED','CLEANUP_OR_SUMMARY_FAILED','NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE'}
    halted=False
    for case,rec in zip(cases,records):
        cid=case['case_id'];d=source/cid;status=rec['status']
        if status not in allowed or (halted and status!='NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE') or (not halted and status=='NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE'):raise ValueError('status order')
        if rec.get('log') and (rec['log']!=cid+'.log' or sha(source/rec['log'])!=rec['log_sha256']):raise ValueError('log binding')
        if 'summary_sha256' in rec and sha(d/'summary.json')!=rec['summary_sha256']:raise ValueError('summary binding')
        if status=='CLEANUP_OR_SUMMARY_FAILED':halted=True
        if status!='C1_REPLAY_PASS':continue
        if rec.get('returncode')!=0 or not rec.get('log') or not rec.get('summary_sha256'):raise ValueError('missing successful receipt')
        rr,c,f=verify_capture(sp,survey,roster,case,d)
        if f in seen or (rec['family'],rec['frames'])!=(f,len(rr)):raise ValueError('family binding')
        seen.add(f);verified.append((case,rr,c,f));paths.append(d)
    families=[dict(case_id=case['case_id'],split=case['split'],spawn_index=case['spawn_index'],family=f,site_family=rr[0]['site_family'],summary_sha256=sha(source/case['case_id']/'summary.json')) for case,rr,c,f in verified]
    manifest=dict(scope='FROZEN_SPLIT_ASSIGNMENT_REVIEW_ONLY',roster_digest=roster['digest'],families=families,training_allowed=False,formal_sc=False);manifest['digest']=canonical_digest(manifest)
    mp=source/'family_split_manifest.json';cp=source/'coverage.json';rebuilt=coverage(roster,records,verified)
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError('manifest replay mismatch')
    if cp.exists():
        old=json.loads(cp.read_text())
        if old['roster_digest']!=roster['digest'] or old['survey_sha256']!=sha(sp) or old['admission_sha256']!=sha(ledger) or (mp.exists() and old['family_split_manifest_sha256']!=sha(mp)) or any(old[k]!=v for k,v in rebuilt.items()):raise ValueError('coverage replay mismatch')
    # No mutation of existing batches; recover only into new review output.
    out.mkdir(parents=True,exist_ok=False)
    for n in ('survey.json','roster.json','admission.jsonl','attempts.jsonl'):
        if (source/n).is_file():shutil.copy2(source/n,out/n)
    dump(out/'family_split_manifest.json',manifest);rebuilt.update(family_split_manifest_sha256=sha(out/'family_split_manifest.json'),roster_digest=roster['digest'],survey_sha256=sha(sp),admission_sha256=sha(ledger),successes=[str(p.resolve()) for p in paths]);dump(out/'coverage.json',rebuilt)
    for case in cases:
        cid=case['case_id'];d=out/cid
        if (source/(cid+'.log')).is_file():shutil.copy2(source/(cid+'.log'),out/(cid+'.log'))
        if (source/cid/'summary.json').is_file():d.mkdir();shutil.copy2(source/cid/'summary.json',d/'summary.json')
    existing=source/'dynamic_expanded_views';views=existing;recovered=False
    if verified:
        if not existing.exists():views=out/'dynamic_expanded_views';export(paths,views);recovered=True
        rows=views/'rows.jsonl';s=json.loads((views/'summary.json').read_text())
        if s['files']['rows.jsonl']!=sha(rows):raise ValueError('export hash')
        # Exact order and multiplicity (not only set membership).
        expected=[canonical_digest(x) for _,rr,_,_ in verified for x in rr];actual=[canonical_digest(json.loads(l)) for l in rows.open()]
        if actual!=expected:raise ValueError('exported row/raw replay mismatch')
        stats=dynamic_stats(views);selected,info=sample_file(rows,'dynamic_ray',2,7,2*1024*1024);(out/'selected.jsonl').write_bytes(b''.join(x[2] for x in selected));dump(out/'sample_counts.json',info);plot_sample(out,'dynamic_ray','rows.jsonl',selected);dump(out/'dynamic_expanded_stats.json',stats)
    observations=write_observation_references(source,out,verified) if verified else None
    res=dict(scope='EXISTING_CAPTURE_REPLAY_ONLY',observation_reference_counts=observations['counts'] if observations else {},captures=len(verified),planned=len(records),frames=sum(len(x[1]) for x in verified),recovered_missing_export=recovered,source=str(source.resolve()),C3='NOT_EVALUATED',C4='NOT_EVALUATED',training_allowed=False,online_allowed=False,formal_sc=False);dump(out/'replay_summary.json',res);return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
