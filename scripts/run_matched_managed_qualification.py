#!/usr/bin/env python3
"""Matched existing Planner ablations; no new task-label schema or safety authority.
Root search budget is identical; independent certificate replay is outside budget.
Historical task families are development evidence, not independent final C4.
"""
import argparse,json,math,subprocess,sys,time
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest

METHODS=('cheap','cv','base')
OVERLAYS=('start','slow','direction_change','return')

def make_roster(source,fit,cases,budget,checks,response=None):
    if not math.isfinite(budget) or budget<=0 or checks<=0:raise ValueError('budget')
    keys=[]
    for c in cases:
        f,o=c.split(':');f=int(f)
        if f not in (0,1,2) or o not in OVERLAYS or (f,o) in keys:raise ValueError('invalid/duplicate case')
        keys.append((f,o))
    if not keys:raise ValueError('empty roster')
    r=dict(scope='MATCHED_HISTORICAL_DECLARED_TASK_DEVELOPMENT_ONLY',source_rows_sha256=file_sha(source/'rows.json'),factual_weights_sha256=file_sha(fit/'weights.pt'),factual_report_sha256=file_sha(fit/'training_report.json'),cases=[dict(family=f,overlay=o) for f,o in keys],methods=list(METHODS),root_soft_budget_s=budget,max_checks=checks,memoize_slabs=True,task_proposal=False,standalone_fixed_baseline_skipped=True,training_allowed=False,formal_sc=False);r['forecast_knots']=60 if response else 30
    if response:
        r['methods']+=['joint_only','joint_plus_pair'];r['response_receipt_sha256']=file_sha(response/'summary.json');r['response_weights_sha256']={v:file_sha(response/(v+'.pt')) for v in ('joint_only','joint_plus_pair')}
    r['digest']=canonical_digest(r);return r

def independent_replay(d,s):
    from rampd_core.curved_branch_reference import INITIAL,digest
    from rampd_core.multistage_resource_planner import check_public,verify_candidate
    task=s['task'];ws=tuple(task['worlds']);m=s['managed'];policy_file=d/'root_policy.json'
    if digest(task)!=s['task_digest']:raise ValueError('task digest')
    if not m.get('commit'):
        if policy_file.exists() or s['episodes']:raise ValueError('uncommitted policy/episodes')
        return dict(committed=False,independent_root_replay=None,worlds=len(ws),completed_worlds=0,all_worlds_completed=False)
    p=json.loads(policy_file.read_text());check_public(task,ws,{w:z['path'] for w,z in p.items()},0);checks={w:verify_candidate(task,INITIAL,p[w]['path'],p[w]['certificates'],w)['status'] for w in ws}
    episodes=s['episodes'];ids=[e['world'] for e in episodes]
    if sorted(ids)!=sorted(ws):raise ValueError('missing/duplicate episode worlds')
    return dict(committed=True,independent_root_replay=all(v=='PASS' for v in checks.values()),world_checks=checks,worlds=len(ws),completed_worlds=sum(e['completed'] for e in episodes),all_worlds_completed=all(e['completed'] for e in episodes),policy_sha256=file_sha(policy_file))

def run(source,fit,cases,budget,checks,out,response=None):
    from rampd_core.learning.factual_checkpoint import load_factual_only
    source,fit,out=map(Path,(source,fit,out));_,binding=load_factual_only(fit);response=Path(response) if response else None;roster=make_roster(source,fit,cases,budget,checks,response);out.mkdir(parents=True,exist_ok=False);(out/'roster.json').write_text(json.dumps(roster,indent=2));results=[];script=Path(__file__).with_name('probe_managed_tube_pipeline.py');task_binding={}
    with (out/'admission.jsonl').open('x') as ledger:
        for case in roster['cases']:
            f,o=case['family'],case['overlay'];key=f'{f}_{o}'
            for method in roster['methods']:
                name=f'{key}_{method}';d=out/name;ranking='response_direct' if method in ('joint_only','joint_plus_pair') else method;cmd=[sys.executable,str(script),'--source',str(source),'--output',str(d),'--family',str(f),'--dynamic-family',o,'--ranking',ranking,'--forecast-knots',str(roster['forecast_knots']),'--budget',str(budget),'--max-checks',str(checks),'--memoize-slabs','--skip-baseline']
                if method in ('base','joint_only','joint_plus_pair'):cmd+=['--factual-run',str(fit)]
                if ranking=='response_direct':cmd+=['--response-run',str(response),'--response-variant',method]
                t=time.perf_counter();log=out/(name+'.log')
                with log.open('x') as fp:rc=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT).returncode
                r=dict(case=key,method=method,returncode=rc,external_wall_s=time.perf_counter()-t,log_sha256=file_sha(log),status='EXECUTION_FAILED',command=cmd)
                if rc==0:
                    try:
                        s=json.loads((d/'summary.json').read_text());m=s['managed'];td=s['task_digest']
                        if (s['family'],s['dynamic_overlay'],s['ranking'],s['task_proposal'])!=(f,o,ranking,False) or s['forecast_knots']!=roster['forecast_knots'] or task_binding.setdefault(key,td)!=td or (method in ('base','joint_only','joint_plus_pair') and s['weights']['base_binding']!=binding['base_binding']) or (ranking=='response_direct' and (s['weights']['response_variant']!=method or s['weights']['response_sha256']!=roster['response_weights_sha256'][method])):raise ValueError('task/method/weight mismatch')
                        t=time.perf_counter();e=independent_replay(d,s);r.update(e);r['independent_replay_wall_s']=time.perf_counter()-t;r.update(status='REPLAY_PASS' if e['committed'] and e['independent_root_replay'] else 'UNCOMMITTED' if not e['committed'] else 'REPLAY_FAILED',task_digest=td,summary_sha256=file_sha(d/'summary.json'),root_status=m['status'],root_checks=m.get('checks'),root_integrations=m.get('integrations'),root_elapsed_s=m.get('elapsed_s'),root_soft_budget_overrun=m.get('soft_budget_overrun'),ranking_work=s['ranking_work'])
                    except Exception as ex:r.update(status='EVIDENCE_ERROR',reason=f'{type(ex).__name__}: {ex}')
                results.append(r);ledger.write(json.dumps(r,allow_nan=False)+'\n');ledger.flush();print(name,r['status'],flush=True)
    if any(file_sha(p)!=roster[k] for p,k in [(source/'rows.json','source_rows_sha256'),(fit/'weights.pt','factual_weights_sha256'),(fit/'training_report.json','factual_report_sha256')]):raise ValueError('source mutated during batch')
    report=dict(scope=roster['scope'],roster_digest=roster['digest'],runs=len(results),by_method={m:dict(attempted=sum(r['method']==m for r in results),root_committed_and_replayed=sum(r['method']==m and r['status']=='REPLAY_PASS' for r in results),all_worlds_completed=sum(r['method']==m and r['status']=='REPLAY_PASS' and r['all_worlds_completed'] for r in results),uncommitted=sum(r['method']==m and r['status']=='UNCOMMITTED' for r in results),failed=sum(r['method']==m and r['status'] not in ('UNCOMMITTED','REPLAY_PASS') for r in results)) for m in roster['methods']},results=results,notes=['root independent replay is outside search budget; external wall includes episode execution and process startup','uncommitted is not a negative viability label','Base/CV/Cheap and optional direct response ablation; not event/margin/deadline head value; 6s only when matched response arms supplied','historical families previously examined; no independent generalization'],C4='MATCHED_DEVELOPMENT_EVIDENCE_NOT_AUTOMATIC_PASS',training_allowed=False,physical_authorization=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--fit',required=True,type=Path);p.add_argument('--cases',nargs='+',required=True);p.add_argument('--budget',type=float,default=45);p.add_argument('--max-checks',type=int,default=64);p.add_argument('--output',required=True,type=Path);p.add_argument('--response',type=Path);a=p.parse_args();print(json.dumps(run(a.source,a.fit,a.cases,a.budget,a.max_checks,a.output,a.response),indent=2))
