#!/usr/bin/env python3
"""Six predeclared training-only inner-lane conditions; no old failure mutation."""
import argparse,json,sys,subprocess,math
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from produce_dynamic_ray_coverage import verify_roster,verify_capture,sha,dump
from dynamic_ray_site_contract import eligible_entry
from rampd_core.datasets.split_manifest import canonical_digest
from export_dynamic_ray_views import run as export


def plan(source):
    source=Path(source);sp=source/'survey.json';s=json.loads(sp.read_text());r=json.loads((source/'roster.json').read_text());verify_roster(sp,r)
    rows=list(map(json.loads,(source/'admission.jsonl').open()));cases=r['cases']
    if len(rows)!=len(cases) or any(any(x.get(k)!=v for k,v in c.items()) for x,c in zip(rows,cases)):raise ValueError('prior ledger')
    new=[];mapping={73:74,345:346,416:417}
    for old,idx in mapping.items():
        a,b=map(lambda i:eligible_entry(s,i)['waypoint'],(old,idx));site=next(x for x in r['sites'] if x['spawn_index']==old)
        if site['split']!='training' or a['road_id']!=b['road_id'] or a['section_id']!=b['section_id'] or abs(a['lane_id'])-abs(b['lane_id'])!=1 or math.hypot(a['x_m']-b['x_m'],a['y_m']-b['y_m'])>6:raise ValueError('adjacent lane identity')
        for profile in ('approach','depart'):
            x=next(x for x in rows if x['spawn_index']==old and x['profile']==profile and x['offset_m']==2.5)
            if x['status']!='CAPTURE_FAILED' or 'spawn failed vehicle.carlamotors.carlacola' not in (source/x['log']).read_text() or sha(source/x['log'])!=x['log_sha256']:raise ValueError('original failure identity')
            new.append(dict(split='training',spawn_index=idx,profile=profile,offset_m=2.5,case_id=f'ray_{idx}_{profile}_2.5',parent_spawn_index=old,parent_road_id=a['road_id'],original_failed_case=x['case_id']))
    z=dict(scope='SAME_TRAINING_ROADS_NEW_LANES_NOT_NEW_INDEPENDENT_SITES',old_roster_digest=r['digest'],old_ledger_sha256=sha(source/'admission.jsonl'),survey_sha256=sha(sp),cases=new,training_allowed=False,formal_sc=False);z['digest']=canonical_digest(z);return z


def run(source,out,execute=False,host='127.0.0.1',port=2000,confirm=False):
    if execute and not confirm:raise ValueError('isolated world and exclusive tick required')
    source,out=map(Path,(source,out));z=plan(source);sp=source/'survey.json';s=json.loads(sp.read_text());r=json.loads((source/'roster.json').read_text());out.mkdir(parents=True,exist_ok=False);dump(out/'roster.json',z);records=[];good=[];halt=False
    if execute:
        with (out/'admission.jsonl').open('x') as f:
            for c in z['cases']:
                d=out/c['case_id'];log=out/(c['case_id']+'.log');rec=dict(c,status='NOT_ATTEMPTED_AFTER_CLEANUP_FAILURE' if halt else 'CAPTURE_FAILED')
                if not halt:
                    cmd=[sys.executable,str(Path(__file__).with_name('probe_carla_semantic_visibility.py')),'--host',host,'--port',str(port),'--expected-map',r['map'],'--steps',str(r['steps']),'--paired-raw','--motion-profile',c['profile'],'--spawn-index',str(c['spawn_index']),'--site-survey',str(sp),'--blocker-distance-m',str(r['blocker_distance_m']),'--blocker-offset-m','2.5','--confirm-isolated-world','--confirm-exclusive-tick','--output',str(d)]
                    with log.open('x') as g:rc=subprocess.run(cmd,stdout=g,stderr=subprocess.STDOUT).returncode
                    rec.update(returncode=rc,log=log.name,log_sha256=sha(log));p=d/'summary.json'
                    if p.is_file():
                        rec['summary_sha256']=sha(p)
                        try:halt=bool(json.loads(p.read_text())['cleanup_errors'])
                        except (ValueError,KeyError):halt=True
                    else:halt=d.exists() or rc==0
                    if halt:rec['status']='CLEANUP_OR_SUMMARY_FAILED'
                    elif rc==0:
                        try:rr,_,fam=verify_capture(sp,s,r,c,d)
                        except Exception as e:rec.update(status='C1_REPLAY_FAILED',reason=str(e))
                        else:rec.update(status='C1_REPLAY_PASS',frames=len(rr),family=fam);good.append(d)
                records.append(rec);f.write(json.dumps(rec)+'\n');f.flush()
        if good:export(good,out/'views')
    report=dict(scope=z['scope'],planned=len(z['cases']),executed=execute,admitted=len(good),records=records,training_allowed=False,formal_sc=False);dump(out/'summary.json',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=2000);p.add_argument('--confirm-isolated-world',action='store_true');p.add_argument('--confirm-exclusive-tick',action='store_true');a=p.parse_args();print(json.dumps(run(a.source,a.output,a.execute,a.host,a.port,a.confirm_isolated_world and a.confirm_exclusive_tick),indent=2))
