#!/usr/bin/env python3
"""Bounded parallel DAG for the remaining scoped RAMP-D acceptance tracks.
Independent jobs continue on a missing input; dependent jobs are blocked.
No report overwrite, no mathematical authorization from exit codes.
"""
import argparse,concurrent.futures as cf,json,os,sys,subprocess,time
from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    cmd: tuple
    deps: tuple=()
    inputs: tuple=()
    result: Path|None=None
    env: tuple=()

def execute_graph(jobs,out,root,max_workers=2):
    if max_workers<1:raise ValueError('max workers')
    if any(not set(j.deps)<=set(jobs) for j in jobs.values()):raise ValueError('unknown dependency')
    out.mkdir(parents=True,exist_ok=False);logs=out/'logs';logs.mkdir();state={};running={};base=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1');base['PYTHONPATH']=str(root/'python')+os.pathsep+base.get('PYTHONPATH','')
    def run(name,j):
        missing=[str(p) for p in j.inputs if not Path(p).is_file()];now=time.monotonic()
        if missing:return dict(status='BLOCKED_INPUT',missing=missing,command=list(map(str,j.cmd)))
        try:
            with (logs/(name+'.log')).open('w') as f:r=subprocess.run(list(map(str,j.cmd)),cwd=root,env=dict(base,**dict(j.env)),stdout=f,stderr=subprocess.STDOUT,check=False)
            ok=r.returncode==0 and (j.result is None or (j.result.is_file() and j.result.stat().st_size>0))
            if ok and j.result is not None and j.result.suffix=='.json':
                try:
                    evidence=json.loads(j.result.read_text());ok=isinstance(evidence,dict) and evidence.get('formal_sc',False) is False and evidence.get('full_joint_training_allowed',False) is False
                    if name=='native_regression':ok=ok and evidence.get('status')=='CONDITIONAL_NATIVE_AND_FINITE_SUBGATES_ONLY' and evidence.get('full_sc_certified') is False
                    if name=='scored_planner':ok=ok and evidence['reports']['1']['executed_episodes']==6 and evidence['reports']['2']['executed_episodes']==0
                    if name=='eight':ok=ok and len(evidence['first_batch_denominators'])==8 and all(v>0 for v in evidence['first_batch_denominators'].values())
                    if name in ('staged8','staged32'):ok=ok and len(evidence['results'])==9 and evidence['release_default_weights_changed'] is False and all(all(v['norm']>0 and v['denominator']>0 for v in r['gradient_audit'].values()) for r in evidence['results'])
                    if name=='lazy_search':ok=ok and evidence['reports']['1']['executed_episodes']==6 and evidence['reports']['2']['comparisons']['score']['status']=='INFEASIBLE_FINITE'
                    if name=='moving_curve':ok=ok and evidence['executed_episodes']==6 and evidence['collision_lower']>0
                    if name=='queue_conditions':ok=ok and evidence['source_runs']>0 and len(evidence['results'])==9 and evidence['counts']['validation']['positive']>0
                    if name=='world_coupling':ok=ok and evidence['metrics']['coupled_unsupported']==0 and evidence['hard_support_reduction_allowed'] is False
                    if name=='derived_stream':ok=ok and evidence['status']=='SCOPED_DERIVATION_COMPLETE' and all((j.result.parent/n).is_file() for n in evidence['output_sha256'])
                except (ValueError,KeyError,TypeError):ok=False
            if ok and j.result is not None and j.result.suffix=='.xml':
                try:
                    from xml.etree import ElementTree as ET
                    suites=list(ET.parse(j.result).iter('testsuite'));ok=bool(suites) and sum(int(x.get('tests',0)) for x in suites)>0 and all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped'))
                except (ValueError,ET.ParseError):ok=False
            return dict(status='PASS_SCOPED_JOB' if ok else 'FAILED',returncode=r.returncode,seconds=time.monotonic()-now,command=list(map(str,j.cmd)),result=str(j.result) if j.result else None)
        except OSError as e:return dict(status='FAILED',error=str(e))
    def write():
        s=dict(status='SCOPED_JOBS_COMPLETE' if len(state)==len(jobs) and all(x['status']=='PASS_SCOPED_JOB' for x in state.values()) else 'INCOMPLETE_OR_PARTIAL',jobs=state,requested_jobs=list(jobs),formal_sc=False,full_joint_training_allowed=False,real_simulator_verified=False);tmp=out/'summary.tmp';tmp.write_text(json.dumps(s,indent=2));tmp.replace(out/'summary.json')
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        while len(state)<len(jobs):
            for name,j in jobs.items():
                if name in state or name in running or not all(d in state for d in j.deps):continue
                if any(state[d]['status']!='PASS_SCOPED_JOB' for d in j.deps):state[name]=dict(status='BLOCKED_DEPENDENCY',dependencies=list(j.deps));continue
                if len(running)<max_workers:running[name]=pool.submit(run,name,j)
            if not running:
                if len(state)==len(jobs):break
                # A blocked dependency may have just resolved in a non-topological dict order.
                if any(n not in state and all(d in state for d in j.deps) for n,j in jobs.items()):continue
                raise ValueError('cyclic dependency')
            cf.wait(running.values(),return_when=cf.FIRST_COMPLETED)
            for n,f in list(running.items()):
                if f.done():state[n]=f.result();del running[n];print(n,state[n]['status'],flush=True)
            write()
    write();return json.loads((out/'summary.json').read_text())

def graph(root,report,cache,grid,previous,lib=None,build=None):
    py=sys.executable;s=root/'scripts';build=build or report/'native_build';lib=lib or build/'librampd_interval.so';native=(('A5_NATIVE_BUILD_DIR',str(build)),('RAMPD_INTERVAL_LIB',str(lib)));source=grid/'transition_labels';marked=grid/'marked_7';cert=report/'curve_branch/certificates.json';world=previous/'scoped_world';task=report/'task_heads';cache_files=tuple(cache/f for f in ('manifest.json','summary.json','training.jsonl','validation.jsonl'));grid_files=tuple(source/f for f in ('source_runs.jsonl','training.jsonl','validation.jsonl'));mark_files=tuple(marked/f for f in ('summary.json','event_direct.pt','observation_direct.pt'))
    # With --native-lib use supplied library for scoped replay; server default
    # builds fresh. CTest/full regression still needs a real build directory.
    jobs={'integrity':Job((py,s/'verify_release.py'))}
    if build==report/'native_build' and lib==build/'librampd_interval.so':
        jobs['configure']=Job(('cmake','-S',root,'-B',build,'-DCMAKE_BUILD_TYPE=Release'),('integrity',));jobs['native_build']=Job(('cmake','--build',build,'-j','4'),('configure',),result=lib);nd=('native_build',)
    else:nd=('integrity',)
    jobs.update({
      'wait_context':Job((py,s/'probe_wait_context.py','--cache',cache,'--output',report/'wait_context'),('integrity',),cache_files,report/'wait_context/summary.json'),
      'reconcile':Job((py,s/'reconcile_world_heads.py','--source',source,'--weights',marked,'--output',report/'reconcile'),('integrity',),grid_files+mark_files,report/'reconcile/summary.json'),
      'curve_branch':Job((py,s/'run_curved_branch.py','--output',report/'curve_branch'),nd,(lib,),report/'curve_branch/summary.json',native),
      'coverage':Job((py,s/'audit_planning_coverage.py','--certificates',cert,'--output',report/'coverage'),('curve_branch',),(cert,lib),report/'coverage/summary.json',native),
      'teacher':Job((py,s/'export_curved_branch_teacher.py','--certificates',cert,'--output',report/'branch_teacher'),('curve_branch',),(cert,lib),report/'branch_teacher/summary.json',native),
      'task_heads':Job((py,s/'train_curve_task_heads.py','--certificates',cert,'--output',task),('curve_branch',),(cert,lib),task/'summary.json',native),
      'eight':Job((py,s/'train_scoped_eight.py','--source',source,'--marked',marked,'--world',world,'--task-dir',task,'--certificates',cert,'--output',report/'eight_routed'),('task_heads','reconcile'),grid_files+mark_files+(world/'summary.json',world/'weights.pt',cert,lib),report/'eight_routed/summary.json',native),
      'scored_planner':Job((py,s/'run_scored_curve_planner.py','--certificates',cert,'--task-dir',task,'--output',report/'scored_planner'),('coverage','task_heads'),(cert,lib),report/'scored_planner/summary.json',native),
      'queue_conditions':Job((py,s/'probe_queue_conditions.py','--source',source/'source_runs.jsonl','--output',report/'queue_conditions'),('integrity',),(source/'source_runs.jsonl',),report/'queue_conditions/summary.json'),
      'world_coupling':Job((py,s/'audit_world_coupling.py','--source',source,'--marked',marked,'--output',report/'world_coupling'),('integrity',),grid_files+mark_files,report/'world_coupling/summary.json'),
      'lazy_search':Job((py,s/'probe_lazy_curve_search.py','--certificates',cert,'--task-dir',task,'--output',report/'lazy_search'),('task_heads',),(cert,lib,task/'weights.pt'),report/'lazy_search/summary.json',native),
      'moving_curve':Job((py,s/'run_moving_curve.py','--certificates',cert,'--output',report/'moving_curve'),('curve_branch',),(cert,lib),report/'moving_curve/summary.json',native),
      'derived_stream':Job((py,s/'export_derived_supervision.py','--cache',cache,'--manifest',cache/'manifest.json','--raw-split','validation','--limit','50','--queue-context','--output',report/'derived_stream'),('integrity',),cache_files,report/'derived_stream/summary.json'),
      'learning_regression':Job(('bash',s/'validate_learning_pilot.sh'),('integrity',),result=report/'learning_regression/learning.xml',env=(('REPORT_DIR',str(report/'learning_regression')),)),
      'cleanup_regression':Job(('bash',s/'validate_cleanup_regression.sh'),('integrity',),result=report/'cleanup_regression/status.txt',env=(('REPORT_DIR',str(report/'cleanup_regression')),)),
      'native_regression':Job(('bash',s/'validate_native_regression.sh'),nd,(lib,build/'CTestTestfile.cmake'),report/'native_regression/a75_acceptance.json',native+(('REPORT_DIR',str(report/'native_regression')),('RAMPD_RESTRICTED_SOURCE',''),('RAMPD_RESTRICTED_CERTS',''))),
    })
    for updates in (8,32):
        name='staged'+str(updates)
        jobs[name]=Job((py,s/'probe_staged_supervision.py','--source',source,'--marked',marked,'--world',world,'--task-dir',task,'--certificates',cert,'--updates',str(updates),'--output',report/name),('task_heads',),grid_files+mark_files+(world/'summary.json',world/'weights.pt',cert,lib),report/name/'summary.json',native)
    return jobs

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/senzeyu2/code/RAMP-D'));p.add_argument('--output',type=Path);p.add_argument('--cache',type=Path);p.add_argument('--grid',type=Path);p.add_argument('--previous',type=Path);p.add_argument('--native-lib',type=Path);p.add_argument('--native-build',type=Path);p.add_argument('--jobs',type=int,default=2);p.add_argument('--select',nargs='+');a=p.parse_args();root=a.root.resolve();reports=root/'reports';out=(a.output or reports/'phase7bc_staged').resolve();out.mkdir(parents=True,exist_ok=False);jobs=graph(root,out,(a.cache or reports/'phase7bc_relation/factual_external').resolve(),(a.grid or reports/'phase7bc_converge').resolve(),(a.previous or reports/'phase7bc_conditional').resolve(),a.native_lib.resolve() if a.native_lib else None,a.native_build.resolve() if a.native_build else None)
    if a.select:
        chosen=set(a.select)
        if not chosen<=set(jobs):raise ValueError('unknown job name')
        while True:
            q=chosen|{d for n in chosen for d in jobs[n].deps}
            if q==chosen:break
            chosen=q
        jobs={n:j for n,j in jobs.items() if n in chosen}
    r=execute_graph(jobs,out/'dag',root,a.jobs);print(r['status']);raise SystemExit(0 if r['status']=='SCOPED_JOBS_COMPLETE' else 1)
