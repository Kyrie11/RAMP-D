#!/usr/bin/env python3
"""Freeze CARLA split/condition roster before measurement; capture and replay all.
No automatic training grant. A new directory is required for every execution.
"""
import argparse,collections,json,math,subprocess,sys
from pathlib import Path
from dynamic_ray_site_contract import VERSION,OFFSETS,PROFILES,eligible_entry,sha,config_key,same_plan
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.carla_map_identity import require_map
from export_dynamic_ray_views import replay,run as export


def dump(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)

def freeze(survey_path,training,validation,min_sep):
    s=json.loads(Path(survey_path).read_text())
    if s.get('contract')!=VERSION or (s['steps'],s['blocker_distance_m'],s['profiles'],s['offsets'])!=(20,9.,list(PROFILES),list(OFFSETS)):raise ValueError('requires current V2 default coverage survey')
    if not math.isfinite(min_sep) or min_sep<=0:raise ValueError('invalid separation')
    if not training or not validation or len(training)>4 or len(validation)>2:raise ValueError('select 1-4 training and 1-2 validation sites; shortfall recorded')
    if len(set(training+validation))!=len(training+validation):raise ValueError('duplicate or cross-split spawn index')
    selected=[];cases=[]
    for split,indices in [('training',training),('validation',validation)]:
        for i in indices:
            e=eligible_entry(s,i);w=e['waypoint'];xyz=e['projection']['source_pose_xyz_m']
            for old in selected:
                if w['road_id']==old['road_id']:raise ValueError('one site per road group across both splits')
                if math.dist(xyz[:2],old['xyz_m'][:2])<min_sep:raise ValueError(f'site separation below {min_sep}m: {i} and {old["spawn_index"]}')
            selected.append(dict(split=split,spawn_index=i,road_id=w['road_id'],lane_id=w['lane_id'],xyz_m=xyz))
            for profile in PROFILES:
                for offset in OFFSETS:
                    cases.append(dict(split=split,spawn_index=i,profile=profile,offset_m=offset,case_id=f'ray_{i}_{profile}_{offset:g}'))
    r=dict(scope='PREDECLARED_RAY_COVERAGE_REVIEW_ONLY',survey_sha256=sha(survey_path),map=s['map'],map_sha256=s['source']['opendrive_sha256'],steps=20,blocker_distance_m=9.,min_site_separation_m=min_sep,site_counts=dict(training=len(training),validation=len(validation)),target_site_counts=dict(training=4,validation=2),sites=selected,cases=cases,training_allowed=False,formal_sc=False)
    r['digest']=canonical_digest(r);return r

def verify_roster(survey_path,roster):
    a={k:[x['spawn_index'] for x in roster['sites'] if x['split']==k] for k in ('training','validation')}
    if roster!=freeze(survey_path,a['training'],a['validation'],roster['min_site_separation_m']):raise ValueError('roster/survey binding mismatch')

def verify_capture(survey_path,survey,roster,case,d):
    s=json.loads((d/'summary.json').read_text());b=s.get('site_survey_binding',{});e=eligible_entry(survey,case['spawn_index'])
    require_map(s['map'],roster['map'])
    if b.get('server_version')!=survey['server_version']:raise ValueError('capture/survey server version mismatch')
    if (b.get('survey_sha256'),b.get('spawn_index'),s['source']['opendrive_sha256'],s['motion_profile'],s['blocker_offset_m'],s['blocker_distance_m'],len(s['target_distances_m']))!=(roster['survey_sha256'],case['spawn_index'],roster['map_sha256'],case['profile'],case['offset_m'],roster['blocker_distance_m'],roster['steps']):raise ValueError('capture/roster identity mismatch')
    if s['site']['chosen_waypoint']!=e['waypoint'] or s['site']['chosen_start_projection_audit']!=e['projection'] or not same_plan(b['plan'],e['plans'][config_key(case['profile'],case['offset_m'])]):raise ValueError('capture/survey geometry mismatch')
    if sha(survey_path)!=roster['survey_sha256']:raise ValueError('survey changed during capture')
    return replay(d)

def coverage(roster,admission,verified):
    per={};site_success=collections.defaultdict(set);successful_cases=collections.Counter()
    for case,rr,c,f in verified:
        split=case['split'];site_success[split].add(case['spawn_index']);successful_cases[case['spawn_index']]+=1
        key=f'{split}/IDX={case["spawn_index"]}/{case["profile"]}/offset={case["offset_m"]:g}'
        arm={a:[x['target_hit_count'] for x in rr if x['arm']==a] for a in ('A','AA','B')};A,AA,B=(arm[a] for a in ('A','AA','B'))
        per[key]=dict(case_id=case['case_id'],family=f,frames=len(rr),arm_hits={a:dict(positive=sum(n>0 for n in h),zero=sum(n==0 for n in h),min=min(h),max=max(h),mean=sum(h)/len(h),sequence=h) for a,h in arm.items()},AA_count_equal_steps=sum(x==y for x,y in zip(A,AA)),AA_semantic_byte_matches=c.get('AA_semantic_byte_matches',0),B_reduced_positive_vs_A_steps=sum(0<b<a for a,b in zip(A,B)),B_reduced_positive_vs_A_and_AA_steps=sum(0<b<min(a,aa) for a,aa,b in zip(A,AA,B)),B_zero_both_baselines_positive_steps=sum(b==0 and a>0 and aa>0 for a,aa,b in zip(A,AA,B)),B_hit_state_transitions=sum((a>0)!=(b>0) for a,b in zip(B,B[1:])),snapshot_verified_triplet_steps=c.get('snapshot_verified_triplet_steps',0))
    by_split={}
    for split in ('training','validation'):
        planned=[x for x in roster['cases'] if x['split']==split];records=[x for x in admission if x['split']==split];selected=[x for x in roster['sites'] if x['split']==split];data=[v for k,v in per.items() if k.startswith(split+'/')]
        by_split[split]=dict(planned=len(planned),admitted=sum(x['status']=='C1_REPLAY_PASS' for x in records),failure_statuses=dict(collections.Counter(x['status'] for x in records if x['status']!='C1_REPLAY_PASS')),planned_sites=len(selected),successful_sites=len(site_success[split]),complete_sites=sum(successful_cases[x['spawn_index']]==6 for x in selected),target_sites=roster['target_site_counts'][split],frames=sum(x['frames'] for x in data),verified_triplets=sum(x['snapshot_verified_triplet_steps'] for x in data),reduced_positive_steps=sum(x['B_reduced_positive_vs_A_and_AA_steps'] for x in data),B_hit_state_transitions=sum(x['B_hit_state_transitions'] for x in data),arm_counts={a:{k:sum(x['arm_hits'][a][k] for x in data) for k in ('positive','zero')} for a in ('A','AA','B')})
    return dict(scope='COVERAGE_DIAGNOSTICS_NOT_DETECTION_OR_TRAINING_GRANT',C1='STRICT_RAW_REPLAY_FOR_ADMITTED_ONLY',C2='MEASURED_PILOT_COVERAGE_NOT_GENERALIZATION',C3='NOT_EVALUATED',C4='NOT_EVALUATED',by_split=by_split,by_condition=per,all_conditions_admitted=len(verified)==len(roster['cases']),target_site_counts_met=all(by_split[k]['complete_sites']==by_split[k]['target_sites'] for k in by_split),training_allowed=False,online_allowed=False,formal_sc=False)

def execute(survey_path,roster_path,out,host,port,confirm_world,confirm_tick):
    if not confirm_world or not confirm_tick:raise ValueError('explicit isolated world and exclusive tick confirmations required')
    roster=json.loads(Path(roster_path).read_text());verify_roster(survey_path,roster);survey=json.loads(Path(survey_path).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'roster.json').write_bytes(Path(roster_path).read_bytes());(out/'survey.json').write_bytes(Path(survey_path).read_bytes());survey_path=out/'survey.json';admission=[];verified=[];paths=[];halt=False
    script=Path(__file__).resolve().parent/'probe_carla_semantic_visibility.py'
    with (out/'admission.jsonl').open('x') as ledger,(out/'attempts.jsonl').open('x') as attempts:
        for case in roster['cases']:
            cid=case['case_id'];d=out/cid;log=out/(cid+'.log');rec=dict(case,path=str(d.resolve()),status='NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE' if halt else 'CAPTURE_FAILED')
            if not halt:
                cmd=[sys.executable,str(script),'--host',host,'--port',str(port),'--expected-map',roster['map'],'--steps',str(roster['steps']),'--paired-raw','--motion-profile',case['profile'],'--spawn-index',str(case['spawn_index']),'--site-survey',str(survey_path),'--blocker-distance-m',str(roster['blocker_distance_m']),'--blocker-offset-m',str(case['offset_m']),'--confirm-isolated-world','--confirm-exclusive-tick','--output',str(d)]
                attempts.write(json.dumps(dict(case,command=cmd))+'\n');attempts.flush()
                with log.open('x') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
                rec.update(returncode=rc,log=log.name,log_sha256=sha(log))
                if (d/'summary.json').is_file():
                    rec['summary_sha256']=sha(d/'summary.json')
                    try:halt=bool(json.loads((d/'summary.json').read_text())['cleanup_errors'])
                    except (ValueError,KeyError):halt=True
                elif d.exists() or rc==0:
                    # A capture directory without a summary may indicate a crash after mutation.
                    halt=True;rec['reason']='missing capture summary; inspect world before restarting'
                if halt:rec.update(status='CLEANUP_OR_SUMMARY_FAILED',reason=rec.get('reason','cleanup errors or unreadable summary; inspect world before restarting'))
                if rc==0 and not halt:
                    try:
                        rr,c,f=verify_capture(survey_path,survey,roster,case,d)
                        if any(x[3]==f for x in verified):raise ValueError('duplicate geometry/profile family')
                        verified.append((case,rr,c,f));paths.append(d);rec.update(status='C1_REPLAY_PASS',family=f,frames=len(rr))
                    except Exception as e:rec.update(status='C1_REPLAY_FAILED',reason=f'{type(e).__name__}: {e}')
            admission.append(rec);ledger.write(json.dumps(rec,allow_nan=False)+'\n');ledger.flush();print(cid,rec['status'],flush=True)
    family_receipts=[dict(case_id=case['case_id'],split=case['split'],spawn_index=case['spawn_index'],family=f,site_family=rr[0]['site_family'],summary_sha256=sha(out/case['case_id']/'summary.json')) for case,rr,c,f in verified]
    split_receipt=dict(scope='FROZEN_SPLIT_ASSIGNMENT_REVIEW_ONLY',roster_digest=roster['digest'],families=family_receipts,training_allowed=False,formal_sc=False)
    split_receipt['digest']=canonical_digest(split_receipt);dump(out/'family_split_manifest.json',split_receipt)
    report=coverage(roster,admission,verified);report.update(family_split_manifest_sha256=sha(out/'family_split_manifest.json'));report.update(roster_digest=roster['digest'],survey_sha256=roster['survey_sha256'],admission_sha256=sha(out/'admission.jsonl'),successes=[str(p.resolve()) for p in paths]);dump(out/'coverage.json',report)
    if paths:
        export(paths,out/'dynamic_expanded_views')
        from audit_model_independent_round import dynamic_stats
        dump(out/'dynamic_expanded_stats.json',dynamic_stats(out/'dynamic_expanded_views'))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);f=sub.add_parser('plan');f.add_argument('--survey',type=Path,required=True);f.add_argument('--training',type=int,nargs='+',required=True);f.add_argument('--validation',type=int,nargs='+',required=True);f.add_argument('--min-site-separation-m',type=float,default=50.);f.add_argument('--output',type=Path,required=True);e=sub.add_parser('execute');e.add_argument('--survey',type=Path,required=True);e.add_argument('--roster',type=Path,required=True);e.add_argument('--host',default='127.0.0.1');e.add_argument('--port',type=int,default=2000);e.add_argument('--confirm-isolated-world',action='store_true');e.add_argument('--confirm-exclusive-tick',action='store_true');e.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.action=='plan':
        r=freeze(a.survey,a.training,a.validation,a.min_site_separation_m);a.output.parent.mkdir(parents=True,exist_ok=True);dump(a.output,r);print('Frozen sites:',r['site_counts'],'planned captures:',len(r['cases']))
    else:
        r=execute(a.survey,a.roster,a.output,a.host,a.port,a.confirm_isolated_world,a.confirm_exclusive_tick);print(json.dumps(r['by_split'],indent=2));sys.exit(0 if r['all_conditions_admitted'] else 4)
